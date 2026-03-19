from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, MessagesState, START
from langchain_core.messages import HumanMessage
from langchain_community.chat_models.ollama import ChatOllama

llm = ChatOllama(model="llama3.1:8b", temperature=0)

def call_model(state: MessagesState):
    response = llm.invoke(state["messages"])
    return {"messages": response}

class InsightAgent:
    def __init__(self):
        self.insights = []
        self.promoted_insights = []
        self.demoted_insights = []
        self.reflections = []

    def generate_insight(self, text: str) -> str:
        """Generate an insight from observation text using the LLM."""
        result = llm.invoke([HumanMessage(content=f"Summarize the key insight from this report: {text}")])
        insight = result.content if hasattr(result, "content") else str(result)
        self.insights.append(insight)
        return insight

    def promote_insight(self, insight: str) -> None:
        if insight in self.insights:
            self.insights.remove(insight)
            self.promoted_insights.append(insight)
            print(f"Promoted: {insight}")
        else:
            print(f"Insight '{insight}' not found in insights.")

    def demote_insight(self, insight: str) -> None:
        if insight in self.promoted_insights:
            self.promoted_insights.remove(insight)
            self.demoted_insights.append(insight)
            print(f"Demoted: {insight}")
        else:
            print(f"Insight '{insight}' not found in promoted insights.")

    def edit_insight(self, old_insight: str, new_insight: str) -> None:
        if old_insight in self.insights:
            index = self.insights.index(old_insight)
            self.insights[index] = new_insight
        elif old_insight in self.promoted_insights:
            index = self.promoted_insights.index(old_insight)
            self.promoted_insights[index] = new_insight
        elif old_insight in self.demoted_insights:
            index = self.demoted_insights.index(old_insight)
            self.demoted_insights[index] = new_insight
        else:
            print(f"Insight '{old_insight}' not found.")
            return
        print(f"Edited: '{old_insight}' to '{new_insight}'")

    def show_insights(self) -> None:
        print("\nCurrent Insights:")
        print(f"Insights: {self.insights}")
        print(f"Promoted Insights: {self.promoted_insights}")
        print(f"Demoted Insights: {self.demoted_insights}")

    def reflect(self, reflexion_prompt: str) -> None:
        builder = StateGraph(MessagesState)
        builder.add_node("reflection", call_model)
        builder.add_edge(START, "reflection")
        graph = builder.compile()
        result = graph.invoke(
            {"messages": [HumanMessage(content=reflexion_prompt)]}
        )
        reflection = result["messages"][-1].content
        self.reflections.append(reflection)
        print(f"Reflection: {reflection}")


if __name__ == "__main__":
    agent = InsightAgent()
    reports = [
        ("Website traffic rose by 15%, but bounce rate jumped from 40% to 55%.", False),
        ("Email open rates improved to 25%, exceeding our 20% goal.", True),
        ("Cart abandonment increased from 60% to 68%, missing the 50% target.", False),
        ("Average order value climbed 8%, surpassing our 5% uplift target.", True),
        ("New subscription sign-ups dipped by 5%, just below our 10% growth goal.", False),
    ]
    
    for text, hit_target in reports:
        insight = agent.generate_insight(text)
        if hit_target:
            agent.promote_insight(insight)
        else:
            agent.demote_insight(insight)
    if agent.promoted_insights:
        original = agent.promoted_insights[0]
        agent.edit_insight(
            original,
            f"Refined: {original} Investigate landing-page UX changes to reduce bounce.",
        )
    agent.show_insights()
    reflection_prompt = (
        "Based on our promoted insights, suggest one high-impact experiment we can "
        f"run next quarter:\n{agent.promoted_insights}"
    )
    agent.reflect(reflection_prompt)
