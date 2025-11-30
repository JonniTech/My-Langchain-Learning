from langchain.messages import SystemMessage,HumanMessage,AIMessage
from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import ChatMistralAI

llm = ChatMistralAI(model_name="mistral-medium",temperature=0)

# Firebase configuration constants
PROJECT_ID = "langchain-e06a1"
SESSION_ID = "langchain-session"
FIREBASE_COLLECTION = "langchain-messages"

#initialize Firebase connection