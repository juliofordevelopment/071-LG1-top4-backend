import io
import contextlib
from typing import TypedDict, Annotated

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, START, END, add_messages


# ─── Configuration ───────────────────────────────────────────────────────────

MAX_ITERATIONS = 3  # Max attempts: 1 initial generation + 2 fix attempts


# ─── LLM Setup ────────────────────────────────────────────────────────────────

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)


# ─── State Definition ─────────────────────────────────────────────────────────

class CodingAssistantState(TypedDict):
    """The data that flows through the graph."""
    messages: Annotated[list, add_messages]
    question: str
    code: str
    error: str
    error_message: str
    iterations: int
    output: str


# ─── Code Execution ──────────────────────────────────────────────────────────

def execute_python_code(code: str) -> dict:
    """Execute Python code safely and return the result."""
    output_buffer = io.StringIO()
    try:
        with contextlib.redirect_stdout(output_buffer):
            exec(code, {"__builtins__": __builtins__})
        return {"success": True, "output": output_buffer.getvalue(), "error": ""}
    except Exception as e:
        return {"success": False, "output": output_buffer.getvalue(), "error": f"{type(e).__name__}: {str(e)}"}


# ─── Prompts ──────────────────────────────────────────────────────────────────

CODE_SYSTEM_PROMPT = """You are a Python coding assistant.

Rules:
- Write ONLY Python code, no explanations.
- Do NOT wrap the code in markdown code blocks.
- Always include print() statements to display results.
- Use only Python standard library modules.
- Keep the code simple and readable.
"""

FIX_SYSTEM_PROMPT = """You are a Python debugging assistant.

You will receive broken Python code and the error message.
Fix the code so it runs without errors.

Rules:
- Write ONLY the corrected Python code, no explanations.
- Do NOT wrap the code in markdown code blocks.
- Keep print() statements to display results.
- Use only Python standard library modules.
"""


# ─── Nodes ────────────────────────────────────────────────────────────────────

def generate(state: CodingAssistantState) -> dict:
    """Node 1: Generate Python code from the user's request."""
    response = llm.invoke([
        SystemMessage(content=CODE_SYSTEM_PROMPT),
        HumanMessage(content=f"Write Python code to: {state['question']}"),
    ])
    code = response.content.strip()
    if code.startswith("```python"):
        code = code.split("```python", 1)[1].rsplit("```", 1)[0].strip()
    elif code.startswith("```"):
        code = code.split("```", 1)[1].rsplit("```", 1)[0].strip()
    return {
        "code": code,
        "iterations": state.get("iterations", 0) + 1,
        "messages": [AIMessage(content=f"Generated code (attempt {state.get('iterations', 0) + 1})")],
    }


def execute(state: CodingAssistantState) -> dict:
    """Node 2: Execute the generated code and check for errors."""
    result = execute_python_code(state["code"])
    if result["success"]:
        return {
            "error": "no",
            "error_message": "",
            "output": result["output"],
            "messages": [AIMessage(content="Code executed successfully!")],
        }
    else:
        return {
            "error": "yes",
            "error_message": result["error"],
            "output": "",
            "messages": [AIMessage(content=f"Execution failed: {result['error']}")],
        }


def fix(state: CodingAssistantState) -> dict:
    """Node 3: Analyze the error and generate fixed code."""
    fix_prompt = (
        f"The following Python code failed:\n\n"
        f"{state['code']}\n\n"
        f"Error:\n{state['error_message']}\n\n"
        f"Please fix the code so it runs correctly."
    )
    response = llm.invoke([
        SystemMessage(content=FIX_SYSTEM_PROMPT),
        HumanMessage(content=fix_prompt),
    ])
    fixed_code = response.content.strip()
    if fixed_code.startswith("```python"):
        fixed_code = fixed_code.split("```python", 1)[1].rsplit("```", 1)[0].strip()
    elif fixed_code.startswith("```"):
        fixed_code = fixed_code.split("```", 1)[1].rsplit("```", 1)[0].strip()
    return {
        "code": fixed_code,
        "iterations": state["iterations"] + 1,
        "messages": [AIMessage(content=f"Fixed code (attempt {state['iterations'] + 1})")],
    }


# ─── Routing Logic ────────────────────────────────────────────────────────────

def should_fix_or_end(state: CodingAssistantState) -> str:
    """Decide whether to fix the code or finish."""
    if state["error"] == "no":
        return "end"
    if state["iterations"] >= MAX_ITERATIONS:
        return "end"
    return "fix"


# ─── Build the Graph ──────────────────────────────────────────────────────────

builder = StateGraph(CodingAssistantState)

builder.add_node("generate", generate)
builder.add_node("execute", execute)
builder.add_node("fix", fix)

builder.add_edge(START, "generate")
builder.add_edge("generate", "execute")
builder.add_conditional_edges("execute", should_fix_or_end, {"fix": "fix", "end": END})
builder.add_edge("fix", "execute")

graph = builder.compile()


# ─── Helper Function (used by the API) ────────────────────────────────────────

def run_coding_assistant(question: str) -> dict:
    """Run the LangGraph coding assistant and return a clean result.

    Args:
        question: The user's coding request in plain English.

    Returns:
        A dict with: code, output, success (bool), iterations (int).
    """
    initial_state = {
        "messages": [HumanMessage(content=question)],
        "question": question,
        "code": "",
        "error": "no",
        "error_message": "",
        "iterations": 0,
        "output": "",
    }

    final_state = graph.invoke(initial_state)

    return {
        "code": final_state["code"],
        "output": final_state["output"],
        "success": final_state["error"] == "no",
        "iterations": final_state["iterations"],
    }
