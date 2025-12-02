from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()

model = ChatMistralAI(model_name="mistral-small-2402")

#Define prompt template for different feedback types
positive_feedback_template = ChatPromptTemplate.from_messages([
    ("system","Your a helpful assistant"),
    ("human","Generate a thank you note for this positive feedback: {feedback}")
])

negative_feedback_template = ChatPromptTemplate.from_messages([
    ("system","Your a helpful assistant"),
    ("human","Generate a response addressing this negative feedback: {feedback}")
])

neutral_feedback_template = ChatPromptTemplate.from_messages([
    ("system","Your a helpful assistant"),
    ("human","Generate a request for more details for this neutral feedback: {feedback}")
])

escalate_feedback_template = ChatPromptTemplate.from_messages([
    ("system","Your a helpful assistant"),
    ("human","Generate a message to escalate this feedback to a human agent feedback: {feedback}")
])

# Define a main feedback template
main_feedback_template = ChatPromptTemplate.from_messages([
    ("system","Your a helpful assistant"),
    ("human","Classify a sentiment of this feedback as positive,neutral,negative or escalate: {feedback}")
])

# Define runnable branches for handling feedback
Branches = RunnableBranch(
    (
        lambda x : "positive" in x, #condition
        positive_feedback_template | model | StrOutputParser() #runnable
    ),
    (
        lambda x: "negative" in x,
        negative_feedback_template | model | StrOutputParser()
    ),
    (
        lambda x: "neutral" in x,
        neutral_feedback_template | model | StrOutputParser()
    ),
    escalate_feedback_template | model | StrOutputParser()
)

# create a combined chain
chain = main_feedback_template | model | StrOutputParser() | Branches

review = "Am not happy with the service a faced a lot of problems during using"
review2 = "Your services are real so good , I enjoyed a lot thank you!"
review3 = "I don't know!"

result = chain.invoke({"feedback":review3})

print(result)