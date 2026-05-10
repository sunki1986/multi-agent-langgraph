
import os
from typing import TypedDict,Annotated,List
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage,BaseMessage
from langgraph.graph import StateGraph, END

load_dotenv()

class AgentState(TypedDict):
    messages: Annotated[List[BaseMessage], "The conversation history between the user and the agent."]
    next_agent: str

llm = ChatOpenAI(model="gpt-4o-mini")
print('**' * 20)
# print(llm.invoke('Tell me a joke about fish').content)
print('**' * 20)

# Define Agents
def researcher_node(state: AgentState):
    if state['next_agent'] == 'researcher_node':
        messages = state['messages'] + [HumanMessage(content='What is the capital of France?')]
        response = llm.invoke(messages)
        print(response.content)
        return {"messages": [HumanMessage(content=response.content, name="Researcher")]}


def writer_node(state: AgentState):
    if state['next_agent'] == 'writer_node':
        messages = state['messages'] + [HumanMessage(content='Write a poem about the sea.')]
        response = llm.invoke(messages)
        print(response.content)
        return {"messages": [HumanMessage(content=response.content, name="Writer")]}
    
def supervisor_node(state: AgentState):
    if state['next_agent'] == 'supervisor_node':
        messages = state['messages'] + [HumanMessage(content='Summarize the research and the poem.')]
        response = llm.invoke(messages)
        print(response.content)
        if len(state["messages"]) <= 1:
            return {"next_agent": "researcher_node"}
    return {"next_agent": "writer_node"}

# Build the graph
workflow = StateGraph(AgentState)
workflow.add_node("supervisor_node", supervisor_node)
workflow.add_node("researcher_node", researcher_node)
workflow.add_node("writer_node", writer_node)

# define the routing of the nodes
workflow.set_entry_point("supervisor_node")
workflow.add_conditional_edges("supervisor_node", lambda x: x['next_agent'], {
    "researcher_node": "researcher_node",
    "writer_node": "writer_node"
})
workflow.add_edge("researcher_node", "supervisor_node")
workflow.add_edge("writer_node", END)


app_graph = workflow.compile()

#fastapi integration
app = FastAPI()

class ChatRequest(BaseModel):
    message: str

@app.post("/chat")
async def chat(request: ChatRequest):
    initial_state = {
        "messages": [HumanMessage(content=request.message, name="User")],
        "next_agent": "supervisor_node"
    }
    result = await app_graph.ainvoke(initial_state)
    return {"response": [m.content for m in result['messages']]}
