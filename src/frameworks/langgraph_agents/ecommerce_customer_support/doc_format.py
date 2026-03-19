from typing import Annotated, Any, List, Dict
from typing_extensions import TypedDict
from langchain_community.chat_models.ollama import ChatOllama
from langgraph.graph import StateGraph, MessagesState, START
from langchain_core.messages import HumanMessage
from pprint import pprint

llm = ChatOllama(model="llama3.1:8b", temperature=0)

reflections = []


def call_model(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": response}


reflexion_prompt = f"""You will be given the history of a past experience in
which you were placed in an environment and given a task to complete. You
were unsuccessful in completing the task. Do not summarize your environment,
but rather think about the strategy and path you took to attempt to complete
the task. Devise a concise, new plan of action that accounts for your mistake
with reference to specific actions that you should have taken. For example,
if you tried A and B but forgot C, then devise a plan to achieve C with
environment-specific actions. You will need this later when you are solving
the same task. Give your plan after "Plan".
Instruction:
I am looking for dairy-free and apple variety packs of chips, with a price
lower than 30.00 dollars
[Search]
Action: search[dairy free and apple variety pack of chips]
Observation:
[Back to Search]
Page 1 (Total results: 50)
[Next >]
[B07HRFJWP8]
Enjoy Life Foods Soft Baked Ovals, Breakfast Bars, Nut Free Bars, Soy Free,
Dairy Free, Non GMO, Gluten Free, Vegan, Variety Pack, 4 Boxes (20 Bars Total)
$100.0
[B01KMHY5PG]
Enjoy Life Soft Baked Chewy Bars, Variety Pack, Nut Free Bars, Soy Free, Dairy
Free, Gluten Free, 6 Boxes (30 Total Bars)
$21.49
[B008D2X8C4]
Enjoy Life Lentil Chips Variety Pack, Dairy Free Chips, Soy Free, Nut Free,
Non GMO, Vegan, Gluten Free, 24 Bags (0.8 oz)
$100.0
Action: think[The first two items are not what I want. The third item is
the dairy free and apple variety pack of chips I want.]
Observation: OK.
Action: click[B008D2X8C4]
Observation:
[Back to Search]
[< Prev]
flavor name [dill and sour cream][garlic & parmesan]
[light sea salt][margherita pizza][thai chili lime][variety pack]
size [0.8 ounce (pack of 24)][4 ounce (pack of 12)]
Price: $100.0
Rating: N.A.
[Description]
[Features]
[Reviews]
[Buy Now]
Action: think[The item has options 'variety pack' and '0.8 ounce (pack of 24)'
and seems good to buy.]
Observation: OK.
Action: click[variety pack]
Observation: You have clicked variety pack.
Action: click[0.8 ounce (pack of 24)]
Observation: You have clicked 0.8 ounce (pack of 24).
Action: click[Buy Now]
STATUS: FAIL
Plan:
"""


def get_completion(prompt: str) -> str:
    """Wraps our call_model helper for one-off text completions."""
    result = llm.invoke([HumanMessage(content=prompt)])
    return result.content


def _generate_reflection_query(trial_log: str, recent_reflections: List[str]) -> str:
    history = "\n\n".join(recent_reflections)
    return f"""{history}
    {trial_log}
    Based on the above, what plan would you follow next? Plan:"""


def update_memory(trial_log_path: str, env_configs: List[Dict[str, Any]]) -> None:
    """Updates the given env_config with the appropriate reflections."""
    with open(trial_log_path, "r") as f:
        full_log: str = f.read()
    env_logs: List[str] = full_log.split("#####\n\n#####")
    assert len(env_logs) == len(env_configs), f"bad: {env_logs}"
    for i, env in enumerate(env_configs):
        if not env["is_success"] and not env["skip"]:
            memory: List[str] = env["memory"][-3:] if len(env["memory"]) > 3 else env["memory"]
            reflection_query = _generate_reflection_query(env_logs[i], memory)
            reflection = get_completion(reflection_query)
            env_configs[i]["memory"] += [reflection]


builder = StateGraph(MessagesState)
builder.add_node("reflexion", call_model)
builder.add_edge(START, "reflexion")
graph = builder.compile()
print(graph.get_graph().draw_ascii())
if __name__ == "__main__":
    result = graph.invoke({"messages": [HumanMessage(content=reflexion_prompt)]})
    reflections.append(result)
    pprint(result)
    env_configs = [{'is_success': False, 'skip': False, 'memory': []}]
    update_memory('trial_log.txt', env_configs)
    pprint(env_configs)