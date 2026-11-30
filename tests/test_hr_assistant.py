"""Offline tests: no OpenAI key or network needed.

The LLM is replaced by AutoGen's ReplayChatCompletionClient, which returns
scripted replies (including a scripted tool call).
"""

import asyncio
from datetime import timedelta
from pathlib import Path

import pytest
from autogen_core import FunctionCall
from autogen_core.models import CreateResult, ModelInfo, RequestUsage
from autogen_ext.models.replay import ReplayChatCompletionClient
from streamlit.testing.v1 import AppTest

import agent_runner
import hr_agent

ROOT = Path(__file__).resolve().parent.parent


def scripted_client(*_args, **_kwargs) -> ReplayChatCompletionClient:
    """First reply asks for a tool call, second reply is the final answer."""
    tool_call = CreateResult(
        finish_reason="function_calls",
        content=[FunctionCall(id="call_1", name="get_leave_balance", arguments='{"employee_id": "E001"}')],
        usage=RequestUsage(prompt_tokens=10, completion_tokens=5),
        cached=False,
    )
    model_info = ModelInfo(
        vision=False,
        function_calling=True,
        json_output=False,
        family="unknown",
        structured_output=False,
    )
    return ReplayChatCompletionClient([tool_call, "E001 has 12 leave days left."], model_info=model_info)


@pytest.fixture
def fake_llm(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(agent_runner, "make_model_client", scripted_client)


# ---- custom tools (plain Python, no LLM) -----------------------------------
def test_leave_balance():
    assert "12 leave days" in hr_agent.get_leave_balance("e001")
    assert "No employee" in hr_agent.get_leave_balance("E999")


def test_working_days_skips_weekends():
    # Mon 2026-12-21 .. Thu 2026-12-31 has 9 working days.
    assert hr_agent.count_working_days("2026-12-21", "2026-12-31").startswith("9 working days")
    assert "Invalid date" in hr_agent.count_working_days("nope", "2026-12-31")
    assert "must not be before" in hr_agent.count_working_days("2026-12-31", "2026-12-21")


def test_open_positions():
    assert "Junior Python Developer" in hr_agent.get_open_positions()
    assert "HR Executive" in hr_agent.get_open_positions("hr")
    assert "No open positions" in hr_agent.get_open_positions("Legal")


def test_policy_lookup_async():
    assert "3 days per week" in asyncio.run(hr_agent.get_company_policy("Remote Work"))
    assert "No policy found" in asyncio.run(hr_agent.get_company_policy("pets"))


# ---- agent runner ------------------------------------------------------------
def test_stream_emits_tool_events_then_answer(fake_llm):
    events = list(
        agent_runner.stream_hr_agent(
            "How many leave days does E001 have?",
            system_message=agent_runner.ROLES["HR assistant"],
            tool_names=["get_leave_balance"],
        )
    )
    kinds = [e.kind for e in events]
    assert kinds.index("tool_call") < kinds.index("tool_result") < kinds.index("answer")
    assert events[kinds.index("tool_call")].name == "get_leave_balance"
    assert "12 leave days" in events[kinds.index("tool_result")].text
    assert events[-1].text == "E001 has 12 leave days left."
    assert events[-1].tokens > 0
    assert events[-1].state  # memory can be saved for the next turn


def test_stream_has_no_tracing_context_errors(fake_llm, caplog):
    """Regression: stepping the async stream across tasks logged an OpenTelemetry 'different Context' error."""
    list(agent_runner.stream_hr_agent("hi", system_message="x", tool_names=["get_leave_balance"]))
    assert "different Context" not in caplog.text
    assert "Failed to detach" not in caplog.text


def test_stream_can_be_stopped_early(fake_llm, caplog):
    stream = agent_runner.stream_hr_agent("hi", system_message="x", tool_names=["get_leave_balance"])
    next(stream)
    stream.close()  # like Streamlit stopping a run mid-answer
    assert "pending" not in caplog.text
    assert "different Context" not in caplog.text


def test_stream_raises_llm_errors(monkeypatch):
    def broken_client(*_args, **_kwargs):
        raise RuntimeError("bad api key")

    monkeypatch.setattr(agent_runner, "make_model_client", broken_client)
    with pytest.raises(RuntimeError, match="bad api key"):
        list(agent_runner.stream_hr_agent("hi", system_message="x"))


# ---- Streamlit UI ------------------------------------------------------------
def test_chat_flow(fake_llm):
    at = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=15)
    assert not at.exception

    at.chat_input[0].set_value("How many leave days does E001 have?").run(timeout=30)
    assert not at.exception, at.exception
    assert not at.error

    messages = at.session_state["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant"]
    assert messages[1]["content"] == "E001 has 12 leave days left."
    assert messages[1]["steps"][0]["name"] == "get_leave_balance"
    assert at.session_state["total_tokens"] > 0
    assert at.session_state["agent_state"]


def test_guided_form_asks_the_assistant(fake_llm):
    at = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=15)
    assert not at.exception
    # Default task is "Check leave balance"; the form writes the question itself.
    assert any("How many leave days does E001 have left?" in m.value for m in at.markdown)

    at.button(key="guide_ask").click().run(timeout=30)
    assert not at.exception, at.exception
    messages = at.session_state["messages"]
    assert messages[0]["content"] == "How many leave days does E001 have left?"
    assert messages[1]["content"] == "E001 has 12 leave days left."


def test_guided_form_blocks_bad_date_range(fake_llm):
    at = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=15)
    at.selectbox(key="guide_task").select("Count working days").run()
    day_before_start = at.date_input(key="guide_start").value - timedelta(days=1)
    at.date_input(key="guide_end").set_value(day_before_start).run()
    assert at.warning
    assert at.button(key="guide_ask").disabled


def test_prompt_builders():
    from datetime import date

    import prompts

    assert prompts.working_days_prompt(date(2026, 12, 21), date(2026, 12, 31), "E001") == (
        "How many working days are between 2026-12-21 and 2026-12-31? "
        "Does E001 have enough leave days for that period?"
    )
    assert prompts.vacancies_prompt("All departments") == "What job vacancies do we have open right now?"
    assert "Data Analyst" in prompts.document_prompt("Welcome email", "Data Analyst")
    assert "Junior Python Developer" in prompts.document_prompt("Job description", "  ")


def test_missing_key_shows_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    at = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=15)
    assert not at.exception
    assert at.error
    assert at.chat_input[0].disabled


def test_hr_data_page_runs_a_tool(fake_llm):
    at = AppTest.from_file(str(ROOT / "streamlit_app.py")).run(timeout=15)
    at.switch_page("app_pages/hr_data.py").run(timeout=15)
    assert not at.exception, at.exception

    at.selectbox(key="explorer_tool").select("get_leave_balance").run()
    at.text_input(key="arg_get_leave_balance_employee_id").set_value("E002")
    at.form_submit_button[0].click().run()
    assert not at.exception
    assert "Ben Carter" in at.code[0].value
