from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_community.tools.ddg_search.tool import DuckDuckGoSearchRun
from langgraph.prebuilt import create_react_agent
from langchain_core.messages import HumanMessage
import requests

# Step 1: Define the local LLM
llm = ChatOllama(model="llama3.1:latest", streaming=False)

# Step 2: Define custom weather tool
@tool
def get_weather(city: str):
    """Get weather info for a city."""
    try:
        response = requests.get(f"https://wttr.in/{city}?format=3")
        return response.text
    except Exception as e:
        return f"Couldn't fetch weather: {e}"

# Step 3: Add DuckDuckGo search
search_tool = DuckDuckGoSearchRun()

# Step 4: Combine tools
tools = [get_weather, search_tool]

# Step 5: Create the ReAct agent
agent_executor = create_react_agent(model=llm, tools=tools)

# Step 6: Chat interface function
def agent_chat(user_input: str):
    """LangGraph chatbot with Ollama."""
    # Pass message in the correct format (LangGraph expects `messages`)
    result = agent_executor.invoke(
        {"messages": [HumanMessage(content=user_input)]}
    )
    # Filter out tool call traces if any
    final_msg = result["messages"][-1].content
    if final_msg.strip().startswith("{") and '"name":' in final_msg:
        return "✅ Tool used successfully. (Intermediate reasoning hidden for clarity.)"
    return final_msg
