# AutoGen HR Assistant Agent

A single-file [AutoGen](https://microsoft.github.io/autogen/) project (`hr_agent.py`) that builds an
HR assistant step by step. Each demo covers one concept from the course:

| # | Concept | Demo | What it shows |
|---|---------|------|---------------|
| 1 | Configuring the LLM | `llm` | `OpenAIChatCompletionClient`, API key from the environment, model override, `temperature` 0 vs 1.2 |
| 2 | First Agent in AutoGen | `first` | `AssistantAgent` + `run_stream` + `Console`; writes a 5-line Junior Python Developer job description |
| 3 | Prompt Engineering | `prompt` | Same task with the system message "HR assistant" / "recruiter" / "lawyer", then a structured system message (role + audience + rules) |
| 4 | Messages | `messages` | `TextMessage`, `TaskResult.messages`, `source`, token usage, multi-turn memory |
| 5 | Observing Agents | `observe` | Iterating `run_stream` events, token counting, `Console(output_stats=True)`, event logging to `agent_events.log` |
| 6 | Tools in Agents | `tools` | `tools=[...]`, the agent choosing and calling several tools, `reflect_on_tool_use` |
| 7 | Custom Tools with Python | `custom` | Plain Python functions (sync and async) with docstrings and type hints, `FunctionTool` schema, direct testing without an LLM |

## Streamlit app: HR assistant chat

The same agent, tools and prompts are also available as a web UI:

```bash
streamlit run streamlit_app.py
```

**Assistant page** (two panels side by side)
- **Left: guided form.** For users who don't know how to ask. Pick a task (leave balance, working days,
  company policy, open vacancies, write an HR document), fill in simple fields, and the question is
  written for you. You see the exact question before you click "Ask assistant".
- **Right: conversation.** Type your own question at the bottom, or use the form.
- Streams the answer token by token (`model_client_stream=True`).
- Shows each tool call as a step in a "Used N tools" timeline: arguments, then result.
- Remembers earlier turns (`agent.save_state()` / `load_state()` kept in `st.session_state`).
- Dark sidebar "Advanced settings": role / system message (HR assistant, recruiter, lawyer or custom),
  temperature, which tools are enabled, `reflect_on_tool_use`, token counter, "New conversation".
- Colours come from `.streamlit/config.toml` (soft blue page, white widgets, navy sidebar). Edit
  `backgroundColor`, `primaryColor` and `[theme.sidebar]` there to change the look.

**HR data and tools page**
- The sample employees and policies the tools read.
- A tool explorer: see the JSON schema AutoGen builds from a function, and run any tool directly without the LLM.

| Concept | Where it appears in the app |
|---------|------------------------------|
| Configuring the LLM | Temperature slider, model from `HR_AGENT_MODEL`, key from `.env` |
| First agent | `agent_runner.py` builds the same `AssistantAgent` as `hr_agent.py` |
| Prompt engineering | Role selector and custom system message |
| Messages | Chat history, `TextMessage` handling, agent memory between turns |
| Observing agents | Live event stream: tool calls, tool results, streamed tokens, token count |
| Tools in agents | Tool toggles, `reflect_on_tool_use` switch |
| Custom tools with Python | Tool explorer page |

## Project layout

```
hr_agent.py         # the 7 concept demos (CLI) + the custom HR tools
streamlit_app.py    # Streamlit entry point (navigation)
app_pages/
  assistant.py      # chat page
  hr_data.py        # sample data + tool explorer
agent_runner.py     # AutoGen -> Streamlit bridge (sync generator of events)
prompts.py          # guided-form choices -> well-formed questions (pure functions)
ui.py               # guided form panel + tool-call timeline rendering
.streamlit/config.toml  # theme colours
tests/              # offline tests (no API key needed)
.env.example        # template for OPENAI_API_KEY / HR_AGENT_MODEL
```

## Tests

The tests replace the LLM with AutoGen's `ReplayChatCompletionClient`, so they need no key and no network:

```bash
pip install pytest
pytest tests
```

## Setup

### macOS / Linux
```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### Windows (PowerShell)
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

Then edit `.env` and put your key in it:
```
OPENAI_API_KEY=your-key-here
```
`hr_agent.py` loads this file with `python-dotenv` (`load_dotenv()`). A real `OPENAI_API_KEY`
environment variable also works. Optional: set `HR_AGENT_MODEL` in `.env` to change the model
(default `gpt-4o-mini`).

## Run

Web app: `streamlit run streamlit_app.py` (see above). Command-line demos:
```bash
python hr_agent.py            # run all 7 demos in order
python hr_agent.py tools      # run one demo: llm | first | prompt | messages | observe | tools | custom
python hr_agent.py --list     # list the demos
```

Running all demos makes about 15 small API calls with `gpt-4o-mini`.

## The HR tools

Defined in `hr_agent.py` with fake in-memory data, so you can run them without any HR system:

| Tool | Type | Purpose |
|------|------|---------|
| `get_leave_balance(employee_id)` | sync | Remaining leave days for an employee (`E001`, `E002`) |
| `count_working_days(start_date, end_date)` | sync | Mon-Fri days between two dates, inclusive |
| `get_company_policy(topic)` | async | Policy text for `remote work`, `notice period` or `probation` |
| `get_open_positions(department="all")` | sync | Current job vacancies, optionally for one department (`Engineering`, `HR`) |

AutoGen builds each tool's schema from the function name, docstring and type hints
(`Annotated[str, "description"]` documents a parameter), so write them for the LLM as the reader.
Invalid input returns a readable message instead of raising, so the model can correct itself.

## Sample output (example; wording will vary)

`python hr_agent.py first`
```
---------- TextMessage (hr_assistant) ----------
1. Write and maintain Python services alongside a senior engineer.
2. Build and test small features using clean, readable code.
3. Debug issues and fix defects reported by the team.
4. Use Git and code reviews to collaborate and learn best practices.
5. Hold a degree or equivalent skills in Python, with a strong willingness to learn.
```

`python hr_agent.py tools`
```
---------- ToolCallRequestEvent (hr_assistant) ----------
[FunctionCall(name='get_leave_balance', arguments='{"employee_id": "E001"}'), FunctionCall(name='count_working_days', ...)]
---------- ToolCallExecutionEvent (hr_assistant) ----------
[FunctionExecutionResult(content='Asha Rao (Python Developer) has 12 leave days left.', ...), ...]
---------- TextMessage (hr_assistant) ----------
E001 requested 9 working days and has 12 left, so yes, there is enough leave. ...
```

## Notes
- "5 lines" is defined in the task text as a numbered list, one sentence per line.
- The API key is loaded from `.env` via `load_dotenv()` (or the `OPENAI_API_KEY` environment variable); it is never hard-coded. `.env` is git-ignored, `.env.example` is the template.
- Every model client is closed in a `finally` block so the script exits cleanly.
- `agent_events.log` is created by the `observe` demo and is git-ignored.
- The system message experiment (demo `prompt`) shows that the same request gives very different
  results depending on the role: neutral duties (HR assistant), selling points (recruiter),
  compliance wording (lawyer).
