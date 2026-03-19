"""Example: Tool use with LangChain - binding tools to a foundation model."""
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI


@tool
def multiply(x: float, y: float) -> float:
    """Multiply 'x' times 'y'."""
    return x * y


@tool
def exponentiate(x: float, y: float) -> float:
    """Raise 'x' to the 'y'."""
    return x**y


@tool
def add(x: float, y: float) -> float:
    """Add 'x' and 'y'."""
    return x + y


tools = [multiply, exponentiate, add]
tool_map = {t.name.lower(): t for t in tools}

# Initialize the LLM and bind the tools
# llm = ChatOpenAI(model="gpt-4o", temperature=0)
llm = ChatOpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # dummy key
    model="llama3.1:8b"
)
llm_with_tools = llm.bind_tools(tools)

query = "What is 393 * 12.25? Also, what is 11 + 49?"
messages = [HumanMessage(content=query)]
ai_msg = llm_with_tools.invoke(messages)
messages.append(ai_msg)

for tool_call in ai_msg.tool_calls:
    selected_tool = tool_map[tool_call["name"].lower()]
    result = selected_tool.invoke(tool_call["args"])
    print(f"{selected_tool.name} {tool_call['args']} -> {result}")
    messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))

final_response = llm_with_tools.invoke(messages)
print(final_response.content)

from pprint import pprint
pprint(messages)