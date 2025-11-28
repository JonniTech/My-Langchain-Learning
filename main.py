from dotenv import load_dotenv
import requests
import os
load_dotenv()

from langchain.agents import create_agent
from langchain.tools import tool


@tool("get_weather",description="Return weather information for a given city",return_direct=False)
def get_weather(city:str):
    response =  requests.get(f"https://api.openweathermap.org/data/2.5/weather?q={city}&appid=ae7b4b49e91d8e6827dac3406b4e1a84&units=metric")
    return response.json()

agent = create_agent(
    model="mistral-medium",
    tools=[get_weather],
    system_prompt="Your a helpful weather assistant"
)

response =agent.invoke({
    "messages":[
        {"role":"user","content":"What is the weather in Dar es salaam?"}
    ]
})

print(response)
print(response["messages"][-1].content)