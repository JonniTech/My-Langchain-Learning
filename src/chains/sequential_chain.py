from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda,RunnableSequence
from langchain_core.output_parsers import StrOutputParser


model = ChatMistralAI(model_name="mistral-medium")

# prompt template
animal_prompt_template = ChatPromptTemplate.from_messages([
    ("system","Your fact experts who know facts about {animal}"),
    ("human","Tell me {fact_count} facts")
])

# define a prompt for translation to Swahili
translation_template =  ChatPromptTemplate.from_messages([
    ("system","Your a translator and convert a provided text to {language}"),
    ("human","Translate the following text to {language} language: {text}")
])

# create individual runnables (steps in chain)
format_prompt =  RunnableLambda(lambda x : animal_prompt_template.format_prompt(**x))
invoke_model = RunnableLambda(lambda x : model.invoke(f"{x}"))
parse_output = RunnableLambda(lambda x : x.content)

prepare_for_translation =  RunnableLambda(lambda output : {"text":output,"language":"Swahili"})

# create a Runnable sequence similar to LCEL chains
# chain = RunnableSequence(first=format_prompt,middle=[invoke_model,prepare_for_translation,translation_template,invoke_model],last=parse_output)
chain = format_prompt | invoke_model | StrOutputParser() | prepare_for_translation | translation_template | invoke_model | StrOutputParser()

result = chain.invoke({"animal":"Cat","fact_count":"three"})

print(result)