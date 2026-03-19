from langchain_community.chat_models import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

# ChatOllama uses Ollama's native API (default: localhost:11434)
llm = ChatOllama(model="llama3.1:8b")
prompt = ChatPromptTemplate.from_messages([("human", "{input}")])
# Traditional chain equivalent:
# chain = LLMChain(prompt=prompt, llm=llm)
# LCEL chain using pipes:
chain = prompt | llm
# Invoke the chain
result = chain.invoke({"input": "What is the capital of France?"})

print(result)



