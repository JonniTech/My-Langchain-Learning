from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser


model = ChatMistralAI(model_name="mistral-medium")

# prompt template
prompt_template = ChatPromptTemplate.from_messages([
    ("system","Your fact experts who know facts about {animal}"),
    ("human","Tell me {fact_count} facts")
])

#create a combined chain using Langchain Expression Language (LCEL)
chain = prompt_template | model | StrOutputParser()

result = chain.invoke({"animal":"elephant","fact_count":"three"})

print(result)