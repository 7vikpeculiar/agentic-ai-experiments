from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
import faiss
import numpy as np
from langchain_community.embeddings import OllamaEmbeddings

# Initialize OpenAI embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# Tool descriptions
tool_descriptions = {
    "query_wolfram_alpha": 
        "Use Wolfram Alpha to compute mathematical, expressions or retrieve information."
    ,
    "trigger_zapier_webhook": 
        "Trigger a Zapier webhook to execute, predefined automated workflows.",
    "send_slack_message": 
        "Send messages to specific Slack channels to, communicate with team members."
}

# Create embeddings for each tool description
tool_embeddings = []
tool_names = []
for tool_name, description in tool_descriptions.items():
    embedding = embeddings.embed_query(description)
    tool_embeddings.append(embedding)
    tool_names.append(tool_name)

# Initialize FAISS vector store
dimension = len(tool_embeddings[0])
index = faiss.IndexFlatL2(dimension)

# Convert list to FAISS-compatible format and normalize for cosine similarity
tool_embeddings_np = np.array(tool_embeddings).astype("float32")
faiss.normalize_L2(tool_embeddings_np)
index.add(tool_embeddings_np)
# Map index to tool functions
def query_wolfram_alpha(expression: str) -> str:
    return "Wolfram Alpha result"

def trigger_zapier_webhook(zap_id: str, payload: dict) -> str:
    return "Zapier webhook triggered"

def send_slack_message(channel: str, message: str) -> str:
    return "Slack message sent"

index_to_tool = {
    0: query_wolfram_alpha,
    1: trigger_zapier_webhook,
    2: send_slack_message,
}

tools_by_name = {
    "query_wolfram_alpha": query_wolfram_alpha,
    "trigger_zapier_webhook": trigger_zapier_webhook,
    "send_slack_message": send_slack_message,
}

llm = ChatOpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama",
    model="llama3.1:8b",
)


def select_tool(query: str, top_k: int = 1) -> list:
    """
    Select the most relevant tool(s) based on the user's query using
    vector-based retrieval.
    Args:
        query (str): The user's input query.
        top_k (int): Number of top tools to retrieve.
    Returns:
        list: List of selected tool functions.
    """
    query_embedding = np.array(embeddings.embed_query(query)).astype("float32").reshape(1, -1)
    faiss.normalize_L2(query_embedding)
    _, I = index.search(query_embedding, top_k)
    selected_tools = [index_to_tool[idx].__name__ for idx in I[0] if idx in index_to_tool]
    return selected_tools


def determine_parameters(query: str, tool_name: str) -> dict:
    """
    Use the LLM to analyze the query and determine the parameters for the tool
    to be invoked.
    Args:
        query (str): The user's input query.
        tool_name (str): The selected tool name.
    Returns:
        dict: Parameters for the tool.
    """
    messages = [
        HumanMessage(
            content=f"Based on the user's query: '{query}', what parameters should be used for the tool '{tool_name}'? Return as JSON with keys: expression, zap_id, payload, channel, message as applicable."
        )
    ]
    response = llm.invoke(messages)
    # Parse LLM response - in production use structured output
    content = response.content if hasattr(response, "content") else str(response)
    parameters = {}
    if tool_name == "query_wolfram_alpha":
        parameters["expression"] = query
    elif tool_name == "trigger_zapier_webhook":
        parameters["zap_id"] = "123456"
        parameters["payload"] = {"data": query}
    elif tool_name == "send_slack_message":
        parameters["channel"] = "#general"
        parameters["message"] = query
    return parameters


if __name__ == "__main__":
    user_query = "Solve this equation: 2x + 3 = 7"
    selected_tools = select_tool(user_query, top_k=1)
    tool_name = selected_tools[0] if selected_tools else None
    if tool_name:
        args = determine_parameters(user_query, tool_name)
        try:
            print(args)
            tool_result = tools_by_name[tool_name](**args)
            print(f"Tool '{tool_name}' Result: {tool_result}")
        except (ValueError, Exception) as e:
            print(f"Error invoking tool '{tool_name}': {e}")
    else:
        print("No tool was selected.")