import os

import streamlit as st

import agent_runner as runner
import ui

if "messages" not in st.session_state:
    st.session_state.messages = []  # what the chat shows
    st.session_state.agent_state = None  # AutoGen agent memory between turns
    st.session_state.total_tokens = 0


def new_conversation() -> None:
    st.session_state.messages = []
    st.session_state.agent_state = None
    st.session_state.total_tokens = 0


st.title(":material/support_agent: HR assistant")
st.caption("Ask in your own words, or use the guided form on the left. Answers come from the HR tools.")

# ---- Sidebar: advanced agent settings --------------------------------------
with st.sidebar:
    st.header("Advanced settings")
    role = st.selectbox(
        "Role (system message)",
        [*runner.ROLES, "Custom"],
        key="role",
        help="Prompt engineering: the same question gets a different answer for each role.",
    )
    if role == "Custom":
        system_message = st.text_area("System message", "You are an HR assistant.", key="custom_prompt")
    else:
        system_message = runner.ROLES[role]
    temperature = st.slider("Temperature", 0.0, 1.5, 0.2, 0.1, key="temperature", help="0 = focused, higher = creative.")
    tool_names = st.pills(
        "Tools",
        list(runner.TOOLS_BY_NAME),
        selection_mode="multi",
        default=list(runner.TOOLS_BY_NAME),
        key="tools",
        help="Turn tools off to see the agent answer without them.",
    )
    reflect = st.toggle(
        "Explain tool results",
        value=True,
        key="reflect",
        help="reflect_on_tool_use: the LLM turns raw tool output into a natural answer.",
    )
    tokens_box = st.empty()  # updated again after each answer
    tokens_box.metric("Tokens used", f"{st.session_state.total_tokens:,}")
    st.button("New conversation", icon=":material/refresh:", on_click=new_conversation, width="stretch")

has_key = bool(os.environ.get("OPENAI_API_KEY"))
if not has_key:
    st.error(
        "Create a `.env` file (copy `.env.example`) with `OPENAI_API_KEY=...`, then restart the app.",
        title="OPENAI_API_KEY is not set",
    )

# ---- Two panels: guided form (left) and conversation (right) ---------------
left, right = st.columns([2, 3], gap="large")

with left:
    guided_prompt = ui.guided_panel(disabled=not has_key)

with right:
    st.subheader("Conversation")
    hint = st.empty()
    if not st.session_state.messages:
        hint.info("No messages yet. Use the guided form, or type your own question below.")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message.get("steps"):
                ui.render_steps(message["steps"])
            st.write(message["content"])

typed_prompt = st.chat_input("Or type your own question", submit_mode="disable", disabled=not has_key)
prompt = typed_prompt or guided_prompt

# ---- Run the agent ---------------------------------------------------------
if prompt:
    hint.empty()
    st.session_state.messages.append({"role": "user", "content": prompt})
    with right:
        with st.chat_message("user"):
            st.write(prompt)

        with st.chat_message("assistant"):
            steps: list[dict] = []
            containers: dict = {}  # call_id -> live step container
            timeline = st.container()  # tool calls appear here, above the answer
            answer_box = st.empty()
            thinking = None
            streamed = ""

            try:
                for event in runner.stream_hr_agent(
                    prompt,
                    system_message=system_message,
                    temperature=temperature,
                    tool_names=tool_names or [],
                    reflect_on_tool_use=reflect,
                    state=st.session_state.agent_state,
                ):
                    if event.kind == "tool_call":
                        if thinking is None:
                            with timeline:
                                thinking = st.status(":shimmer[Using tools]", type="compact", expanded=True)
                        with thinking:
                            step_box = st.status(f"`{event.name}`", type="step")
                            with step_box:
                                st.caption("Arguments")
                                st.code(event.arguments, language="json")
                        containers[event.call_id] = step_box
                        steps.append({"name": event.name, "arguments": event.arguments, "result": "", "is_error": False})
                    elif event.kind == "tool_result":
                        step_box = containers.get(event.call_id)
                        if step_box is not None:
                            with step_box:
                                st.caption("Result")
                                st.write(event.text)
                            step_box.update(state="error" if event.is_error else "complete")
                        for step in steps:
                            if step["name"] == event.name and not step["result"]:
                                step["result"], step["is_error"] = event.text, event.is_error
                                break
                    elif event.kind == "token":
                        streamed += event.text
                        answer_box.markdown(streamed + "▌")
                    elif event.kind == "answer":
                        answer_box.markdown(event.text)
                        if thinking is not None:
                            count = len(steps)
                            thinking.update(
                                label=f"Used {count} tool{'s' if count != 1 else ''}", state="complete", expanded=False
                            )
                        st.session_state.agent_state = event.state
                        st.session_state.total_tokens += event.tokens
                        tokens_box.metric("Tokens used", f"{st.session_state.total_tokens:,}")
                        st.session_state.messages.append(
                            {"role": "assistant", "content": event.text, "steps": steps}
                        )
            except Exception as exc:  # e.g. invalid API key, rate limit, network error
                st.error(str(exc), title="The request failed")
