from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from dotenv import load_dotenv
load_dotenv()

llm = ChatMistralAI(model_name="mistral-medium",temperature=0.7)

template = """Write a {tone} email to a {company} expressing interest in the {position} position.,
 mention my skills in {skills} and my experience with {experience}."""

# convert into a template langchain understand
prompt_template = ChatPromptTemplate.from_template(template=template)

prompt = prompt_template.invoke({
    "tone":"energetic",
    "company":"Tervus",
    "position":"Full stack AI engineer",
    "skills":["FastAPI","Langchain","Langgraph","Next.js","postgres"],
    "experience":"one year"
})

result =  llm.invoke(prompt)

print(result.content)