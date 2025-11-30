from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
load_dotenv()

llm = ChatMistralAI(model_name="mistral-medium",temperature=0.7)

result = llm.invoke("What is langchain?")

print(result.content)