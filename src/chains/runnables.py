from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
load_dotenv()
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda,RunnableSequence


model = ChatMistralAI(model_name="mistral-medium")

# prompt template
prompt_template = ChatPromptTemplate.from_messages([
    ("system","Your fact experts who know facts about {animal}"),
    ("human","Tell me {fact_count} facts")
])

# create individual runnables (steps in chain)
format_prompt =  RunnableLambda(lambda x : prompt_template.format_prompt(**x))
invoke_model = RunnableLambda(lambda x : model.invoke(f"{x}"))
parse_output = RunnableLambda(lambda x : x.content)

# create a Runnable sequence similar to LCEL chains
chain = RunnableSequence(first=format_prompt,middle=[invoke_model],last=parse_output)
# chain = format_prompt | invoke_model | parse_output

result = chain.invoke({"animal":"Tiger","fact_count":"three"})

print(result)