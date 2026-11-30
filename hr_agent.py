"""AutoGen HR Assistant Agent.

One file, seven concepts. Each demo below maps to one topic of the course:

    1. llm      -> Configuring the LLM
    2. first    -> First Agent in AutoGen
    3. prompt   -> Prompt Engineering
    4. messages -> Messages
    5. observe  -> Observing Agents
    6. tools    -> Tools in Agents
    7. custom   -> Custom Tools with Python

Usage:
    python hr_agent.py            # run every demo in order
    python hr_agent.py tools      # run a single demo
    python hr_agent.py --list     # list the demos
"""

import argparse
import asyncio
import logging
import os
import sys
from datetime import date, timedelta
from typing import Annotated

from autogen_agentchat import EVENT_LOGGER_NAME
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.base import TaskResult
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.ui import Console
from autogen_core.tools import FunctionTool
from autogen_ext.models.openai import OpenAIChatCompletionClient
from dotenv import load_dotenv

# Load OPENAI_API_KEY (and optional HR_AGENT_MODEL) from a local .env file.
# Real environment variables still work; .env is git-ignored.
load_dotenv()

# ===========================================================================
# 1. CONFIGURING THE LLM
# ===========================================================================
# The model client is the bridge between an agent and an LLM provider.
# The API key is read from the environment, never hard-coded.
# The model name can be overridden with HR_AGENT_MODEL.
MODEL = os.environ.get("HR_AGENT_MODEL", "gpt-4o-mini")


def make_model_client(temperature: float = 0.2) -> OpenAIChatCompletionClient:
    """Build the LLM client.

    temperature: 0 = focused and repeatable, higher = more creative.
    HR documents should be consistent, so the default is low.
    """
    return OpenAIChatCompletionClient(
        model=MODEL,
        temperature=temperature,
        # api_key is read automatically from OPENAI_API_KEY (set by load_dotenv)
    )


# "5 lines" is ambiguous (bullets? sentences? sections?), so the task text
# defines it explicitly: a numbered list, one sentence per line, nothing else.
JD_TASK = (
    "Write a job description for a Junior Python Developer. "
    "Output exactly 5 lines: a numbered list 1 to 5, one sentence per line. "
    "No title, no intro, no closing text."
)


# ===========================================================================
# 7. CUSTOM TOOLS WITH PYTHON
# ===========================================================================
# A tool is an ordinary Python function. AutoGen turns it into a JSON schema
# for the LLM using three things from the function itself:
#   - the function NAME            -> the tool name
#   - the DOCSTRING                -> what the tool does / when to use it
#   - the TYPE HINTS (+ Annotated) -> the parameters and their descriptions
# So clear names, docstrings and type hints are how you "prompt" a tool.

# Fake HR data so the demo works offline; in real life this is an HR system / DB.
EMPLOYEES: dict[str, dict] = {
    "E001": {"name": "Asha Rao", "role": "Python Developer", "leave_days": 12},
    "E002": {"name": "Ben Carter", "role": "QA Engineer", "leave_days": 3},
}

POLICIES: dict[str, str] = {
    "remote work": "Employees may work remotely up to 3 days per week with manager approval.",
    "notice period": "The standard notice period is 30 days for junior roles and 60 days for senior roles.",
    "probation": "New hires have a 3-month probation period with a review at the end.",
}


OPEN_POSITIONS: list[dict] = [
    {"title": "Junior Python Developer", "department": "Engineering", "location": "Remote", "openings": 2},
    {"title": "QA Engineer", "department": "Engineering", "location": "Chennai", "openings": 1},
    {"title": "HR Executive", "department": "HR", "location": "Bengaluru", "openings": 1},
]


def get_leave_balance(
    employee_id: Annotated[str, "Employee ID such as 'E001'"],
) -> str:
    """Look up the remaining annual leave days for one employee."""
    employee = EMPLOYEES.get(employee_id.upper())
    if employee is None:
        return f"No employee found with ID {employee_id}."
    return f"{employee['name']} ({employee['role']}) has {employee['leave_days']} leave days left."


def count_working_days(
    start_date: Annotated[str, "First day, format YYYY-MM-DD"],
    end_date: Annotated[str, "Last day (inclusive), format YYYY-MM-DD"],
) -> str:
    """Count the working days (Monday to Friday) between two dates, inclusive."""
    try:
        start, end = date.fromisoformat(start_date), date.fromisoformat(end_date)
    except ValueError:
        # Return a readable error so the LLM can correct itself and retry.
        return "Invalid date. Use the format YYYY-MM-DD."
    if end < start:
        return "end_date must not be before start_date."
    days = sum(
        1
        for offset in range((end - start).days + 1)
        if (start + timedelta(days=offset)).weekday() < 5
    )
    return f"{days} working days between {start_date} and {end_date}."


# Tools may also be async (useful when a tool calls a database or web API).
async def get_company_policy(
    topic: Annotated[str, "Policy topic, e.g. 'remote work', 'notice period', 'probation'"],
) -> str:
    """Return the official company policy text for a topic."""
    await asyncio.sleep(0)  # stand-in for a real async lookup
    policy = POLICIES.get(topic.lower().strip())
    if policy is None:
        return f"No policy found for '{topic}'. Known topics: {', '.join(POLICIES)}."
    return policy


def get_open_positions(
    department: Annotated[str, "Department such as 'Engineering' or 'HR'; use 'all' for every department"] = "all",
) -> str:
    """List the current open job positions (vacancies), optionally for one department."""
    wanted = department.lower().strip()
    jobs = [j for j in OPEN_POSITIONS if wanted in ("", "all") or j["department"].lower() == wanted]
    if not jobs:
        departments = sorted({j["department"] for j in OPEN_POSITIONS})
        return f"No open positions for '{department}'. Departments with openings: {', '.join(departments)}."
    return "\n".join(
        f"- {j['title']} ({j['department']}, {j['location']}): {j['openings']} opening(s)" for j in jobs
    )


# The list of tools handed to the agent.
HR_TOOLS = [get_leave_balance, count_working_days, get_company_policy, get_open_positions]


# ===========================================================================
# Helpers
# ===========================================================================
def banner(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def make_agent(
    model_client: OpenAIChatCompletionClient,
    system_message: str = "You are an HR assistant.",
    **kwargs,
) -> AssistantAgent:
    return AssistantAgent(
        name="hr_assistant",
        model_client=model_client,
        system_message=system_message,
        **kwargs,
    )


# ===========================================================================
# DEMOS
# ===========================================================================
async def demo_llm() -> None:
    """1. Configuring the LLM: compare temperatures on the same prompt."""
    banner("1. Configuring the LLM - temperature 0 vs 1.2")
    for temperature in (0.0, 1.2):
        client = make_model_client(temperature=temperature)
        try:
            agent = make_agent(client)
            result = await agent.run(task="Suggest a name for our new-hire welcome program. Reply with the name only.")
            print(f"temperature={temperature}: {result.messages[-1].content}")
        finally:
            await client.close()
    print("(Run again: temperature 0 barely changes, 1.2 varies more.)")


async def demo_first_agent() -> None:
    """2. First Agent: client + AssistantAgent + run_stream + Console."""
    banner("2. First Agent - 5-line job description")
    model_client = make_model_client()
    agent = AssistantAgent(
        name="hr_assistant",
        model_client=model_client,
        system_message="You are an HR assistant.",
    )
    try:
        # AutoGen is async: run_stream yields messages as they are produced,
        # and Console prints them to the terminal.
        await Console(agent.run_stream(task=JD_TASK))
    finally:
        # Close the client so its HTTP connections are released.
        await model_client.close()


async def demo_prompt_engineering() -> None:
    """3. Prompt Engineering: same task, different system messages."""
    banner("3. Prompt Engineering - system_message changes the result")

    # Part A: the role alone changes tone, vocabulary and focus.
    roles = {
        "HR assistant (neutral, structured duties)": "You are an HR assistant.",
        "Recruiter (selling points, growth, culture)": "You are a recruiter.",
        "Lawyer (cautious, compliance wording)": "You are a lawyer.",
    }
    for label, system_message in roles.items():
        client = make_model_client()
        try:
            print(f"\n--- Role: {label}")
            await Console(make_agent(client, system_message).run_stream(task=JD_TASK))
        finally:
            await client.close()

    # Part B: a structured system message (role + audience + rules + format)
    # is more reliable than a one-line role.
    structured = (
        "You are a senior HR assistant at a mid-size software company.\n"
        "Audience: job seekers reading a careers page.\n"
        "Rules:\n"
        "- Use plain, inclusive language; no jargon, no gendered words.\n"
        "- Never invent salary, benefits or perks.\n"
        "- Follow the output format in the task exactly.\n"
    )
    client = make_model_client()
    try:
        print("\n--- Structured system message (role + audience + rules)")
        await Console(make_agent(client, structured).run_stream(task=JD_TASK))
    finally:
        await client.close()


async def demo_messages() -> None:
    """4. Messages: build a message, inspect the result, multi-turn memory."""
    banner("4. Messages - TextMessage, TaskResult, conversation memory")
    client = make_model_client()
    try:
        agent = make_agent(client)

        # A task can be a plain string or an explicit message object.
        # source says who sent it ("user" here).
        message = TextMessage(content="List 3 interview questions for a Python developer.", source="user")
        result = await agent.run(task=message)

        # run() returns a TaskResult; .messages is the whole conversation.
        print(f"stop_reason: {result.stop_reason}")
        for m in result.messages:
            print(f"- {type(m).__name__:<12} source={m.source:<13} usage={m.models_usage}")
        print(f"\nFinal answer:\n{result.messages[-1].content}")

        # The agent remembers earlier turns, so a follow-up works without
        # repeating the context.
        follow_up = await agent.run(task="Now make those questions harder.")
        print(f"\nFollow-up (uses memory):\n{follow_up.messages[-1].content}")
    finally:
        await client.close()


async def demo_observing() -> None:
    """5. Observing Agents: watch every event while the agent works."""
    banner("5. Observing Agents - stream events, tokens and logs")

    # Option A: standard logging. AutoGen publishes its events on a named logger.
    logging.basicConfig(level=logging.WARNING)
    event_logger = logging.getLogger(EVENT_LOGGER_NAME)
    event_logger.addHandler(logging.FileHandler("agent_events.log", mode="w", encoding="utf-8"))
    event_logger.setLevel(logging.INFO)
    print("(Events are also written to agent_events.log)\n")

    client = make_model_client()
    try:
        agent = make_agent(client, tools=HR_TOOLS, reflect_on_tool_use=True)

        # Option B: consume run_stream yourself to see every step as it happens.
        total_tokens = 0
        async for item in agent.run_stream(task="How many leave days does E002 have, and what is the probation policy?"):
            if isinstance(item, TaskResult):
                print(f"\n[done] stop_reason={item.stop_reason}, messages={len(item.messages)}")
                continue
            usage = getattr(item, "models_usage", None)
            if usage:
                total_tokens += usage.prompt_tokens + usage.completion_tokens
            print(f"[{type(item).__name__}] from {item.source}: {str(item.content)[:110]}")
        print(f"[tokens used] {total_tokens}")

        # Option C: Console can print a usage summary for you.
        print("\n--- Same idea using Console(output_stats=True)")
        await Console(agent.run_stream(task="What is the remote work policy?"), output_stats=True)
    finally:
        await client.close()


async def demo_tools() -> None:
    """6. Tools in Agents: give the agent tools and let it decide when to use them."""
    banner("6. Tools in Agents - the agent chooses and calls tools")
    client = make_model_client(temperature=0)
    try:
        agent = make_agent(
            client,
            system_message=(
                "You are an HR assistant. Use the tools for facts about employees, "
                "dates and policies. Never guess these facts."
            ),
            tools=HR_TOOLS,
            # True: after tools run, the LLM writes a natural-language answer.
            # False: the raw tool output is returned as the final message.
            reflect_on_tool_use=True,
        )
        # One question that needs several tools: the agent plans the calls.
        task = (
            "Employee E001 wants leave from 2026-12-21 to 2026-12-31. "
            "Does E001 have enough leave days? Also, what is the notice period policy?"
        )
        # Console shows ToolCallRequestEvent -> ToolCallExecutionEvent -> answer.
        await Console(agent.run_stream(task=task))
    finally:
        await client.close()


async def demo_custom_tools() -> None:
    """7. Custom Tools: see how a Python function becomes a tool schema."""
    banner("7. Custom Tools with Python - function -> schema -> call")

    # FunctionTool wraps a function; .schema is what the LLM actually receives.
    for func in HR_TOOLS:
        tool = FunctionTool(func, description=func.__doc__ or "")
        print(f"\nTool: {tool.name}")
        print(f"  description: {tool.description}")
        print(f"  parameters : {tool.schema['parameters']['properties']}")

    # Tools are plain Python, so test them directly without any LLM first.
    print("\nDirect calls (no LLM):")
    print(" ", get_leave_balance("E001"))
    print(" ", count_working_days("2026-12-21", "2026-12-31"))
    print(" ", await get_company_policy("probation"))
    print(" ", count_working_days("not-a-date", "2026-12-31"))

    # Now let the agent use a tool through natural language.
    client = make_model_client(temperature=0)
    try:
        agent = make_agent(client, tools=HR_TOOLS, reflect_on_tool_use=True)
        await Console(agent.run_stream(task="How many working days are between 2026-12-21 and 2026-12-31?"))
    finally:
        await client.close()


DEMOS = {
    "llm": demo_llm,
    "first": demo_first_agent,
    "prompt": demo_prompt_engineering,
    "messages": demo_messages,
    "observe": demo_observing,
    "tools": demo_tools,
    "custom": demo_custom_tools,
}


async def main(selected: list[str]) -> None:
    for name in selected:
        await DEMOS[name]()


# AutoGen runs on asyncio, so the entry point is asyncio.run(), not top-level code.
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AutoGen HR Assistant demos")
    parser.add_argument("demo", nargs="?", default="all", choices=["all", *DEMOS], help="demo to run (default: all)")
    parser.add_argument("--list", action="store_true", help="list the demos and exit")
    args = parser.parse_args()

    if args.list:
        for key, fn in DEMOS.items():
            print(f"{key:<9} {fn.__doc__}")
        sys.exit(0)

    asyncio.run(main(list(DEMOS) if args.demo == "all" else [args.demo]))
