from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage,AIMessage,SystemMessage

model =  init_chat_model(
    model="mistral-medium",
    temperature=0.5
)

conversation = [
    SystemMessage("Your a helpful assistant"),
    HumanMessage("What is python?"),
    AIMessage("is a programming language"),
    HumanMessage("I need more explanation and code examples")
]

response =  model.invoke(conversation)

print(response.content)