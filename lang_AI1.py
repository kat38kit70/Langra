from typing import TypedDict, List
from langchain_core.messages import HumanMessage , BaseMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv
import os

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")

print("API Key Loaded:", google_api_key is not None)
print("Hello Ketan , How can I help you today..?!")


class AgentState(TypedDict):
    messages: List[BaseMessage]

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=google_api_key,
    disable_streaming=True
)


def process(state: AgentState) -> AgentState:
    response = llm.invoke(state["messages"])

    GREEN = "\033[92m"
    RESET = "\033[0m"

    print(f"\n{GREEN}AI: {response.text}{RESET}")
    return {
        "messages": state["messages"] + [response]
    }


graph = StateGraph(AgentState)

graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)

agent = graph.compile()


user_input = input("Enter: ")
while user_input != "exit":
    agent.invoke({
        "messages": [HumanMessage(content=user_input)]
        })
    user_input = input("Enter: ")
        