from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()

llm =  ChatMistralAI(model_name="mistral-medium")

template = [
    ("system","Your comedian to tell jokes about {topic}"),
    ("human","Tell me {joke_count} jokes")
]

prompt_template = ChatPromptTemplate.from_messages(template)

prompt = prompt_template.invoke({"topic":"ai engineering","joke_count":"two"})

result = llm.invoke(prompt)

print(result.content)