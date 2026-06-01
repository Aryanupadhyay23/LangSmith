import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun
from langchain.agents import create_agent

load_dotenv()

os.environ['LANGCHAIN_PROJECT'] = "Agent"

# Search Tool
search_tool = DuckDuckGoSearchRun()

# Weather Tool
@tool
def get_weather_data(city: str) -> str:
    """Fetch current weather data for a city."""
    
    url = (
        "https://api.weatherstack.com/current"
        "?access_key=f3a054bb6115f732e4ca3a4b9a34ffa2"
        f"&query={city}"
    )
    import requests
    response = requests.get(url)
    return str(response.json())

# LLM
llm = ChatGroq(
    model="openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)

# Agent

agent_executor = create_agent(
    model=llm,
    tools=[search_tool, get_weather_data],
    system_prompt="You are a helpful assistant."
)

# Run
response = agent_executor.invoke(
    {
        "messages": [{"role": "user", "content": "What is the current temp of kurukshetra"}]
    }
)

print("\nFinal Answer:")
print(response["messages"][-1].content)