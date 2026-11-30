"""Bridge between AutoGen (async) and the Streamlit UI (synchronous script).

The UI calls `stream_hr_agent(...)` like a normal generator and receives simple
`AgentEvent` objects, so no UI code has to know about asyncio or AutoGen types.
This is the same agent, tools and model client as in `hr_agent.py`.
"""

import asyncio
import inspect
from collections.abc import AsyncIterator, Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.base import TaskResult
from autogen_agentchat.messages import (
    ModelClientStreamingChunkEvent,
    TextMessage,
    ToolCallExecutionEvent,
    ToolCallRequestEvent,
    ToolCallSummaryMessage,
)

# Importing hr_agent also runs load_dotenv(), so .env is read before the UI checks the key.
from hr_agent import HR_TOOLS, make_model_client

TOOLS_BY_NAME = {tool.__name__: tool for tool in HR_TOOLS}

# Added to every role so the agent uses the tools instead of guessing HR facts.
TOOL_RULES = (
    " Use the tools for facts about employees, dates, policies and job openings; never guess them."
    " If a tool finds nothing, say so plainly."
)

# Prompt engineering: the same agent behaves differently per system message.
ROLES = {
    "HR assistant": "You are an HR assistant." + TOOL_RULES,
    "Recruiter": "You are a recruiter. Focus on selling points, growth and team culture." + TOOL_RULES,
    "Lawyer": "You are an employment lawyer. Be cautious and use compliance-minded wording." + TOOL_RULES,
}


@dataclass
class AgentEvent:
    """One thing the UI should show.

    kind: "token" (streamed text), "tool_call", "tool_result" or "answer" (final).
    """

    kind: str
    text: str = ""
    name: str = ""
    call_id: str = ""
    arguments: str = ""
    is_error: bool = False
    tokens: int = 0
    state: dict[str, Any] | None = None  # agent memory, only on "answer"


def call_tool(name: str, **kwargs: str) -> str:
    """Run one HR tool directly (no LLM). Handles sync and async tools."""
    func = TOOLS_BY_NAME[name]
    if inspect.iscoroutinefunction(func):
        return asyncio.run(func(**kwargs))
    return func(**kwargs)


async def _run(
    task: str,
    system_message: str,
    temperature: float,
    tool_names: Sequence[str],
    reflect_on_tool_use: bool,
    state: dict[str, Any] | None,
) -> AsyncIterator[AgentEvent]:
    client = make_model_client(temperature=temperature)
    try:
        tools = [TOOLS_BY_NAME[name] for name in tool_names]
        agent = AssistantAgent(
            name="hr_assistant",
            model_client=client,
            system_message=system_message,
            tools=tools or None,
            reflect_on_tool_use=reflect_on_tool_use and bool(tools),
            model_client_stream=True,  # emit ModelClientStreamingChunkEvent token chunks
        )
        if state:
            await agent.load_state(state)  # restore memory from earlier turns

        total_tokens = 0
        answer = ""
        async for item in agent.run_stream(task=task):
            if isinstance(item, TaskResult):
                continue
            usage = getattr(item, "models_usage", None)
            if usage:
                total_tokens += usage.prompt_tokens + usage.completion_tokens

            if isinstance(item, ModelClientStreamingChunkEvent):
                yield AgentEvent("token", text=item.content)
            elif isinstance(item, ToolCallRequestEvent):
                for call in item.content:
                    yield AgentEvent("tool_call", name=call.name, call_id=call.id, arguments=call.arguments)
            elif isinstance(item, ToolCallExecutionEvent):
                for result in item.content:
                    yield AgentEvent(
                        "tool_result",
                        name=result.name,
                        call_id=result.call_id,
                        text=result.content,
                        is_error=result.is_error,
                    )
            elif isinstance(item, (TextMessage, ToolCallSummaryMessage)) and item.source != "user":
                answer = item.content

        yield AgentEvent("answer", text=answer, tokens=total_tokens, state=await agent.save_state())
    finally:
        # Always release the HTTP client, even if the user stops the run.
        await client.close()


def stream_hr_agent(
    task: str,
    *,
    system_message: str,
    temperature: float = 0.2,
    tool_names: Sequence[str] = (),
    reflect_on_tool_use: bool = True,
    state: dict[str, Any] | None = None,
) -> Iterator[AgentEvent]:
    """Run the HR agent and yield AgentEvents as they happen (sync generator)."""
    loop = asyncio.new_event_loop()
    events = _run(task, system_message, temperature, tool_names, reflect_on_tool_use, state)
    try:
        while True:
            try:
                yield loop.run_until_complete(events.__anext__())
            except StopAsyncIteration:
                break
    finally:
        loop.run_until_complete(events.aclose())
        loop.close()
