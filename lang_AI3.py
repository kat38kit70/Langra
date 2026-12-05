from typing import Annotated, Sequence, TypedDict
from dotenv import load_dotenv

from langchain_core.messages import BaseMessage
from langchain_core.messages import ToolMessage
from langchain_core.messages import SystemMessage

from langchain_google_genai import ChatGoogleGenerativeAI

from langchain_core.tools import tool

from langgraph.graph.message import add_messages
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode
import os

load_dotenv()

google_api_key = os.getenv("GOOGLE_API_KEY")


class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage] , add_messages]



@tool
def add(a: int , b: int):
    """This is an addition function that adds two numbers together"""

    return a + b

@tool
def subtract(a: int , b: int):
    """Subtraction function"""

    return a - b


@tool
def multiply(a: int , b: int):
    """multiplication function"""
    return a * b

tools = [add , subtract , multiply]

model = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite",google_api_key=google_api_key).bind_tools(tools)


def model_call(state:AgentState) -> AgentState:
    system_prompt = SystemMessage(content = "You are my AI assistant , please answer my query to the best of your ability.Give answer in human reable format")

    response = model.invoke([system_prompt] + list(state["messages"]))
    return {"messages": [response]}


def should_continue(state: AgentState):
    messages = state["messages"]
    last_message = messages[-1]
    if not last_message.tool_calls:
        return "end"
    else:
        return "continue"
    
graph = StateGraph(AgentState)

graph.set_entry_point("our_agent")

graph.add_node("our_agent", model_call)

tool_node = ToolNode(tools=tools)

graph.add_node("tools", tool_node)

graph.add_conditional_edges(
    "our_agent",
    should_continue,
    {
        "continue": "tools",
        "end": END,
    },
)

graph.add_edge("tools", "our_agent")

app = graph.compile()


def print_stream(stream):
    for s in stream:
        message = s["messages"][-1]
        if isinstance(message , tuple):
            print(message.text)
        else:
            message.pretty_print()

inputs = {"messages": [("user" , " Add 40 + 12 and then multiply the result by 6.Also tell me a wild joke please.")]}
print_stream(app.stream(inputs , stream_mode = "values"))