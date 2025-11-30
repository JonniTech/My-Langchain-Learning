from dotenv import load_dotenv
load_dotenv()
from langchain.messages import SystemMessage,AIMessage,HumanMessage
from langchain_mistralai import ChatMistralAI

llm = ChatMistralAI(model_name="mistral-medium",temperature=0)

chat_history= []

system_message = SystemMessage("Your helpful medical assistant")
chat_history.append(system_message)

while True:
    query = input("You: ")
    if query.lower() == "exit":
        break

    chat_history.append(HumanMessage(content=query))

    result = llm.invoke(chat_history)

    chat_history.append(AIMessage(content=result.content))

    print(f"AI: {result.content}")

print("---------chat history ---------")
print(chat_history)