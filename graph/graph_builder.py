import sys
sys.path.append(".")

from typing import Callable
from langchain_core.messages import ToolMessage
from langchain_core.runnables import Runnable, RunnableLambda
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from agents.primary_assistant import assistant_runnable, check_validation
from agents.purchase_specialist import purchase_specialist_runnable
from agents.sales_specialist import sales_specialist_runnable
from agents.tools import (
    ToPurchaseSpecialistAssistant, ToSalesSpecialistAssistant,
    CompleteOrEscalate, get_recommendation, purchase_product, cancel_purchase, check_item_status, check_sales_record,
    restock, update_item_status
)
from .state import State
import config

# ---------- Helper nodes ----------
def get_user_info_node(state: State):
    user = check_validation.invoke({})
    return {"user_info": user}

def create_entry_node(assistant_name: str, new_dialog_state: str) -> Callable:
    def entry_node(state: State) -> dict:
        tool_call_id = state["messages"][-1].tool_calls[0]["id"]
        return {
            "messages": [
                ToolMessage(
                    content=f"The assistant is now the {assistant_name}. Use your tools to help the user. Call CompleteOrEscalate when done.",
                    tool_call_id=tool_call_id,
                )
            ],
            "dialog_state": new_dialog_state,
        }
    return entry_node

def pop_dialog_state(state: State) -> dict:
    messages = []
    if state["messages"][-1].tool_calls:
        messages.append(
            ToolMessage(
                content="Resuming dialog with host assistant.",
                tool_call_id=state["messages"][-1].tool_calls[0]["id"],
            )
        )
    return {"dialog_state": "pop", "messages": messages}

def handle_tool_error(state) -> dict:
    error = state.get("error")
    tool_calls = state["messages"][-1].tool_calls
    return {
        "messages": [
            ToolMessage(content=f"Error: {repr(error)}", tool_call_id=tc["id"])
            for tc in tool_calls
        ]
    }

def create_tool_node_with_fallback(tools: list):
    return ToolNode(tools).with_fallbacks([RunnableLambda(handle_tool_error)], exception_key="error")

# ---------- Assistant wrapper ----------
class Assistant:
    def __init__(self, runnable: Runnable):
        self.runnable = runnable

    def __call__(self, state: State):
        while True:
            result = self.runnable.invoke(state)
            if not result.tool_calls and (not result.content or (isinstance(result.content, list) and not result.content[0].get("text"))):
                messages = state["messages"] + [("user", "Respond with a real output.")]
                state = {**state, "messages": messages}
            else:
                break
        return {"messages": result}

# ---------- Routing functions ----------
def route_primary_assistant(state: State):
    route = tools_condition(state)
    if route == END:
        return END
    tool_calls = state["messages"][-1].tool_calls
    if tool_calls:
        name = tool_calls[0]["name"]
        if name == ToPurchaseSpecialistAssistant.__name__:
            if state.get("user_info") is None:
                raise ValueError("Unauthorized user")
            return "enter_purchase_specialist"
        elif name == ToSalesSpecialistAssistant.__name__:
            if state.get("user_info") is None:
                raise ValueError("Unauthorized user")
            return "enter_sales_specialist"
        return "primary_assistant_tools"
    raise ValueError("Invalid route")

def route_purchase_specialist(state: State):
    route = tools_condition(state)
    if route == END:
        return END
    tool_calls = state["messages"][-1].tool_calls
    if any(tc["name"] == CompleteOrEscalate.__name__ for tc in tool_calls):
        return "leave_skill"
    return "purchase_specialist_tools"

def route_sales_specialist(state: State):
    route = tools_condition(state)
    if route == END:
        return END
    tool_calls = state["messages"][-1].tool_calls
    if any(tc["name"] == CompleteOrEscalate.__name__ for tc in tool_calls):
        return "leave_skill"
    return "sales_specialist_tools"

# ---------- Build graph ----------
def build_graph():
    builder = StateGraph(State)

    # Primary assistant subgraph
    builder.add_node("get_user_info", get_user_info_node)
    builder.add_node("primary_assistant", Assistant(assistant_runnable))
    builder.add_edge(START, "get_user_info")
    builder.add_edge("get_user_info", "primary_assistant")
    builder.add_node("primary_assistant_tools", create_tool_node_with_fallback([check_validation]))
    builder.add_conditional_edges(
        "primary_assistant",
        route_primary_assistant,
        ["primary_assistant_tools", "enter_purchase_specialist", "enter_sales_specialist", END],
    )
    builder.add_edge("primary_assistant_tools", "primary_assistant")

    # Purchase specialist subgraph
    builder.add_node("enter_purchase_specialist", create_entry_node("Purchase Specialist", "purchase_specialist"))
    builder.add_node("purchase_specialist", Assistant(purchase_specialist_runnable))
    builder.add_edge("enter_purchase_specialist", "purchase_specialist")
    builder.add_node("purchase_specialist_tools", create_tool_node_with_fallback([
        get_recommendation, purchase_product, cancel_purchase, check_item_status
    ]))
    builder.add_conditional_edges(
        "purchase_specialist",
        route_purchase_specialist,
        ["purchase_specialist_tools", "leave_skill", END],
    )
    builder.add_edge("purchase_specialist_tools", "purchase_specialist")

    # Sales specialist subgraph
    builder.add_node("enter_sales_specialist", create_entry_node("Sales Specialist", "sales_specialist"))
    builder.add_node("sales_specialist", Assistant(sales_specialist_runnable))
    builder.add_edge("enter_sales_specialist", "sales_specialist")
    builder.add_node("sales_specialist_tools", create_tool_node_with_fallback([
        check_sales_record, restock, update_item_status
    ]))
    builder.add_conditional_edges(
        "sales_specialist",
        route_sales_specialist,
        ["sales_specialist_tools", "leave_skill", END],
    )
    builder.add_edge("sales_specialist_tools", "sales_specialist")

    # Leave skill node
    builder.add_node("leave_skill", pop_dialog_state)
    builder.add_edge("leave_skill", "primary_assistant")

    return builder.compile()