from langchain.tools import tool
from langchain_openai.chat_models import ChatOpenAI
from langchain.schema import SystemMessage, HumanMessage, AIMessage
from langchain_core.messages.tool import ToolMessage
from langgraph.graph import StateGraph, END
# -- 1) Define our single business tool
from langchain_google_genai import ChatGoogleGenerativeAI

# Create LLM at module level (main thread) to avoid "no event loop" in ThreadPoolExecutor.
# Use transport="rest" to avoid gRPC async channel which requires an event loop.
# llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0, transport="rest")

# Use a model that supports tool calling (llama3.1+, qwen2.5, etc.)
# Run: ollama pull llama3.1:8b
llm = ChatOpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # dummy key
    model="llama3.1:8b"
)

@tool
def cancel_order(order_id: str) -> str:
    """Cancel an order that hasn't shipped."""
    # (Here you'd call your real backend API)
    return f"Order {order_id} has been cancelled."
# -- 2) The agent "brain": invoke LLM, run tool, then invoke LLM again
def call_model(state):
    msgs = state["messages"]
    order = state.get("order", {"order_id": "UNKNOWN"})
    # System prompt tells the model exactly what to do
    prompt = (
            f'''You are an ecommerce support agent.
    ORDER ID: {order['order_id']}
    If the customer asks to cancel, call cancel_order(order_id)
    and then send a simple confirmation.
    Otherwise, just respond normally.'''
    )
    full = [SystemMessage(content=prompt)] + msgs
    # 1st LLM pass: decides whether to call our tool
    first = llm.bind_tools([cancel_order]).invoke(full)
    out = [first]
    if getattr(first, "tool_calls", None):
        # run the cancel_order tool
        tc = first.tool_calls[0]
        result = cancel_order.invoke(tc["args"])
        out.append(ToolMessage(content=result, tool_call_id=tc["id"]))
        # 2nd LLM pass: generate the final confirmation text
        second = llm.invoke(full + out)
        out.append(second)
    return {"messages": out}

# -- 3) Wire it all up in a StateGraph
def construct_graph():
    g = StateGraph({"order": None, "messages": []})
    g.add_node("assistant", call_model)
    g.set_entry_point("assistant")
    g.add_edge("assistant", END)
    return g.compile()
graph = construct_graph()

if __name__ == "__main__":
    example_order = {"order_id": "B73973"}
    convo = [HumanMessage(content='''Please cancel order #B73973.
I found a cheaper option elsewhere.''')]
    result = graph.invoke({"order": example_order, "messages": convo})
    print(result["messages"])
    assert any("cancel_order" in str(m) for m in result["messages"]), "Cancel order tool not called"
    assert any("cancelled" in m.content.lower() for m in result["messages"]), "Confirmation message missing"
    print("✅ Agent passed minimal evaluation.")
