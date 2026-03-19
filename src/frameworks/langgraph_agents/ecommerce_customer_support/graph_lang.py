"""
Customer support routing graph using LangGraph.
Classifies support requests as billing or technical, routes to appropriate handlers,
and consolidates responses.
"""
import logging
from typing import TypedDict

from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage
from langgraph.graph import END, StateGraph

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

# Initialize LLM
llm = ChatOllama(model="llama3.1:8b", temperature=0)


class SupportState(TypedDict):
    user_message: str
    user_id: str
    issue_type: str
    step_result: str
    response: str


# --- Node definitions ---


def categorize_issue(state: SupportState) -> SupportState:
    logger.info("[categorize] Input: user_message=%r", state["user_message"])
    prompt = (
        f"Classify this support request as 'billing' or 'technical'.\n\n"
        f"Message: {state['user_message']}"
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    kind = response.content.strip().lower()
    # Normalize: extract "billing" or "technical" if LLM returns extra text
    if "billing" in kind:
        kind = "billing"
    elif "technical" in kind:
        kind = "technical"
    logger.info("[categorize] Output: issue_type=%r", kind)
    return {**state, "issue_type": kind}


def handle_invoice(state: SupportState) -> SupportState:
    step_result = f"Invoice details for {state['user_id']}"
    logger.info("[handler] invoice -> step_result=%r", step_result)
    return {**state, "step_result": step_result}


def handle_refund(state: SupportState) -> SupportState:
    step_result = "Refund process initiated"
    logger.info("[handler] refund -> step_result=%r", step_result)
    return {**state, "step_result": step_result}


def handle_login(state: SupportState) -> SupportState:
    step_result = "Password reset link sent"
    logger.info("[handler] login -> step_result=%r", step_result)
    return {**state, "step_result": step_result}


def handle_performance(state: SupportState) -> SupportState:
    step_result = "Performance metrics analyzed"
    logger.info("[handler] performance -> step_result=%r", step_result)
    return {**state, "step_result": step_result}


def summarize_response(state: SupportState) -> SupportState:
    details = state.get("step_result", "")
    logger.info("[summarize] Input: step_result=%r", details)
    prompt = (
        f"Write a concise customer reply based on: {details}\n"
        "Reply with plain text only, no quotes or markdown."
    )
    response = llm.invoke([HumanMessage(content=prompt)])
    summary = response.content.strip()
    # Strip surrounding quotes if LLM wrapped the whole response
    if (len(summary) >= 2 and summary[0] == summary[-1]
            and summary[0] in ('"', "'")):
        summary = summary[1:-1]
    logger.info("[summarize] Output: response=%r", summary)
    return {**state, "response": summary}


# --- Router functions ---


def route_handler(state: SupportState) -> str:
    """Route to the appropriate handler based on issue type and message content."""
    msg = state["user_message"].lower()
    if state["issue_type"] == "billing":
        route = "invoice" if "invoice" in msg else "refund"
    else:
        route = "login" if "login" in msg else "performance"
    logger.info("[route] issue_type=%r, message_keywords=invoice:%s login:%s -> %s",
               state["issue_type"], "invoice" in msg, "login" in msg, route)
    return route


# --- Build the graph ---

graph_builder = StateGraph(SupportState)

graph_builder.add_node("categorize", categorize_issue)
graph_builder.add_node("invoice", handle_invoice)
graph_builder.add_node("refund", handle_refund)
graph_builder.add_node("login", handle_login)
graph_builder.add_node("performance", handle_performance)
graph_builder.add_node("summarize", summarize_response)

graph_builder.set_entry_point("categorize")
graph_builder.add_conditional_edges(
    "categorize",
    route_handler,
    {"invoice": "invoice", "refund": "refund", "login": "login", "performance": "performance"},
)

graph_builder.add_edge("invoice", "summarize")
graph_builder.add_edge("refund", "summarize")
graph_builder.add_edge("login", "summarize")
graph_builder.add_edge("performance", "summarize")
graph_builder.add_edge("summarize", END)

graph = graph_builder.compile()

# --- Execute ---

if __name__ == "__main__":
    logger.info("=== Starting graph execution ===")
    initial_state: SupportState = {
        "user_message": "Hi, I need help with refunding order for 2234",
        "user_id": "U1234",
        "issue_type": "",
        "step_result": "",
        "response": "",
    }
    result = graph.invoke(initial_state)
    logger.info("=== Graph execution complete ===")
    print("\n--- Final response ---")
    print(result["response"])
