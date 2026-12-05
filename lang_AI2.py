import os
from typing import TypedDict, List , Union
from langchain_core.messages import HumanMessage , AIMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from dotenv import load_dotenv

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")

name = input("What should I call you..?  ")
print(f"Hello {name} , How can I help you today..?!")



class AgentState(TypedDict):
    messages: List[Union[HumanMessage , AIMessage]]


llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    google_api_key=google_api_key,
    disable_streaming=True
)


def process(state: AgentState) -> AgentState:
    response = llm.invoke(state["messages"])

    print(f"\nAI: {response.text}")


    return {
        "messages": state["messages"] + [response]
    }

graph = StateGraph(AgentState)

graph.add_node("process", process)
graph.add_edge(START, "process")
graph.add_edge("process", END)
agent = graph.compile()
conversation_history = []

user_input = input("Enter: ")
while user_input != "exit":
    conversation_history.append(HumanMessage(content=user_input))
    result = agent.invoke({"messages": conversation_history})
    conversation_history = result["messages"]
    user_input = input("Enter: ")


with open("logging.txt" , "w") as file:
    file.write("Your Conversation Log:\n")
    for message in conversation_history:
        if isinstance(message , HumanMessage):
            file.write(f"You: {message.content}\n")
        elif isinstance(message , AIMessage):
            file.write(f"AI: {message.content}\n\n")
    file.write("End of Conversation")

print("Conversation saved to logging.txt")
