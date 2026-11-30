"""Turn guided-form choices into well-formed questions for the assistant.

Pure functions, no Streamlit: users pick options instead of having to know
how to phrase a prompt, and these functions write the prompt for them.
"""

from datetime import date

TASKS = [
    "Check leave balance",
    "Count working days",
    "Company policy",
    "Open job vacancies",
    "Write an HR document",
]

ALL_DEPARTMENTS = "All departments"

DOCUMENTS = {
    "Job description": (
        "Write a 5-line job description for a {role}. "
        "Output exactly 5 lines: a numbered list 1 to 5, one sentence per line."
    ),
    "Interview questions": "Give me 5 interview questions for a {role}, each with one short line on what it tests.",
    "Welcome email": "Write a short, friendly welcome email for a new {role} starting on Monday.",
    "Rejection email": "Write a polite rejection email for a {role} candidate after the final interview.",
}


def leave_prompt(employee_id: str) -> str:
    return f"How many leave days does {employee_id} have left?"


def working_days_prompt(start: date, end: date, employee_id: str | None = None) -> str:
    text = f"How many working days are between {start.isoformat()} and {end.isoformat()}?"
    if employee_id:
        text += f" Does {employee_id} have enough leave days for that period?"
    return text


def policy_prompt(topic: str) -> str:
    return f"What is our {topic} policy? Explain it in simple words."


def vacancies_prompt(department: str) -> str:
    if department == ALL_DEPARTMENTS:
        return "What job vacancies do we have open right now?"
    return f"What job vacancies do we have open in {department}?"


def document_prompt(kind: str, role: str) -> str:
    return DOCUMENTS[kind].format(role=role.strip() or "Junior Python Developer")
