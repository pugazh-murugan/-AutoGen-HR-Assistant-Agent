"""Small Streamlit rendering helpers shared by the app pages."""

from datetime import date, timedelta

import streamlit as st

import prompts
from hr_agent import EMPLOYEES, OPEN_POSITIONS, POLICIES


def render_steps(steps: list[dict]) -> None:
    """Replay the tool calls of a finished answer as a collapsed timeline."""
    count = len(steps)
    with st.status(f"Used {count} tool{'s' if count != 1 else ''}", type="compact", state="complete"):
        for step in steps:
            with st.status(
                f"`{step['name']}`",
                type="step",
                state="error" if step["is_error"] else "complete",
            ):
                st.caption("Arguments")
                st.code(step["arguments"], language="json")
                st.caption("Result")
                st.write(step["result"])


def _employee_label(employee_id: str) -> str:
    return f"{employee_id} - {EMPLOYEES[employee_id]['name']}"


def guided_panel(disabled: bool = False) -> str | None:
    """Show a form that writes the question for the user.

    Returns the finished question when the user clicks "Ask assistant",
    otherwise None.
    """
    with st.container(border=True):
        st.subheader("Ask with a guided form")
        st.caption("Not sure how to ask? Pick a task and fill in the details. The question is written for you.")

        task = st.selectbox("What do you need?", prompts.TASKS, key="guide_task")
        ready = True

        if task == "Check leave balance":
            employee = st.selectbox("Employee", list(EMPLOYEES), format_func=_employee_label, key="guide_employee")
            question = prompts.leave_prompt(employee)

        elif task == "Count working days":
            start_col, end_col = st.columns(2)
            start = start_col.date_input("From", value=date.today(), key="guide_start")
            end = end_col.date_input("To", value=date.today() + timedelta(days=7), key="guide_end")
            employee = st.selectbox(
                "Check leave for (optional)",
                [None, *EMPLOYEES],
                format_func=lambda emp: "Nobody" if emp is None else _employee_label(emp),
                key="guide_days_employee",
            )
            ready = end >= start
            if not ready:
                st.warning("The end date must not be before the start date.")
            question = prompts.working_days_prompt(start, end, employee)

        elif task == "Company policy":
            topic = st.selectbox("Policy topic", list(POLICIES), key="guide_policy")
            question = prompts.policy_prompt(topic)

        elif task == "Open job vacancies":
            departments = sorted({job["department"] for job in OPEN_POSITIONS})
            department = st.selectbox("Department", [prompts.ALL_DEPARTMENTS, *departments], key="guide_department")
            question = prompts.vacancies_prompt(department)

        else:  # Write an HR document
            kind = st.selectbox("Document", list(prompts.DOCUMENTS), key="guide_document")
            role = st.text_input("Job role", "Junior Python Developer", key="guide_role")
            question = prompts.document_prompt(kind, role)

        st.caption("The assistant will be asked:")
        st.markdown(f"> {question}")

        clicked = st.button(
            "Ask assistant",
            icon=":material/send:",
            type="primary",
            width="stretch",
            disabled=disabled or not ready,
            key="guide_ask",
        )
    return question if clicked else None
