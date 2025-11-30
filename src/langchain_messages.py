from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI
from langchain.messages import SystemMessage,AIMessage,HumanMessage

llm = ChatMistralAI(model_name="mistral-medium",max_retries=2)

messages = [
    SystemMessage("Your a senior fullstack software engineer , you have to teach others programming"),
    HumanMessage("What is Javascript?")
]

result = llm.invoke(messages)

print(result.content)
