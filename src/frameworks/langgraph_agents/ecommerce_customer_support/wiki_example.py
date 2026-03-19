from langchain_openai import ChatOpenAI
from langchain_community.tools import WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper
from langchain_core.messages import HumanMessage, ToolMessage

api_wrapper = WikipediaAPIWrapper(top_k_results=1, doc_content_chars_max=300)
tool = WikipediaQueryRun(api_wrapper=api_wrapper)
# Initialize the LLM with GPT-4o and bind the tools
llm = ChatOpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",  # dummy key
    model="llama3.1:8b",
)
llm_with_tools = llm.bind_tools([tool])
messages = [HumanMessage(content="What is the capital of France?")]

ai_msg = llm_with_tools.invoke(messages)
messages.append(ai_msg)
for tool_call in ai_msg.tool_calls:
    raw = tool_call["args"]
    # Normalize: Ollama returns various formats (__arg1, search query, etc.)
    query = raw.get("query") or raw.get("search query") or raw.get("__arg1") or next(iter(raw.values()), "")
    result = tool.invoke({"query": query})
    print(tool.name)
    print(tool_call["args"])
    print(result)
    messages.append(ToolMessage(content=str(result), tool_call_id=tool_call["id"]))
    print()
final_response = llm_with_tools.invoke(messages)
print(final_response.content)

from pprint import pprint
pprint(messages)