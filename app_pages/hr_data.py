import pandas as pd
import streamlit as st
from autogen_core.tools import FunctionTool

import agent_runner as runner
from hr_agent import EMPLOYEES, POLICIES

st.title(":material/database: HR data and tools")
st.caption("The sample data and the custom Python tools the assistant can call.")

st.subheader("Employees")
employees = pd.DataFrame(
    [{"id": emp_id, **details} for emp_id, details in EMPLOYEES.items()],
).rename(columns={"leave_days": "leave days left"})
st.dataframe(employees, hide_index=True, alt="Sample employees with role and remaining leave days")

st.subheader("Policies")
st.table(pd.Series(POLICIES, name="Policy text").rename_axis("Topic"))

st.subheader("Tool explorer")
st.caption("Each tool is a plain Python function. AutoGen builds the schema below from its docstring and type hints.")

tool_name = st.selectbox("Tool", list(runner.TOOLS_BY_NAME), key="explorer_tool")
func = runner.TOOLS_BY_NAME[tool_name]
tool = FunctionTool(func, description=func.__doc__ or "")
properties = tool.schema.get("parameters", {}).get("properties", {})

with st.expander("Schema sent to the LLM", expanded=False):
    st.json(dict(tool.schema), expanded=2)

with st.form(f"call_{tool_name}"):
    values = {
        param: st.text_input(param, help=details.get("description"), key=f"arg_{tool_name}_{param}")
        for param, details in properties.items()
    }
    submitted = st.form_submit_button("Run tool", icon=":material/play_arrow:")

if submitted:
    st.code(runner.call_tool(tool_name, **values), language=None)
