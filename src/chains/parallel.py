from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda,RunnableParallel
from dotenv import load_dotenv
load_dotenv()

model = ChatMistralAI(model_name="mistral-medium",temperature=0)

#prompt template for a movie summary
summary_template = ChatPromptTemplate.from_messages([
    ("system","Your a movie critic"),
    ("human","Provide a briefly summary of the movie {movie_name}")
])


#Define plot analysis step
def analyse_plot(plot):
    analysis_template = ChatPromptTemplate.from_messages([
        ("system","Your a movie critic"),
        ("human","Analyze a plot {plot}. What are the strengths and weaknesses?")
    ])

    return analysis_template.format_prompt(plot=plot)

# Define character analysis step
def character_analysis(plot):
    character_template =  ChatPromptTemplate.from_messages([
        ("system","Your a movie critic"),
        ("human","Analyze characters: {plot} . What are their strengths and weaknesses?")
    ])

    return character_template.format_prompt(plot=plot)


# simplify branches with LCEL
plot_branch_chain = RunnableLambda(lambda x : analyse_plot(x)) | model | StrOutputParser()
characters_branch_chain = RunnableLambda(lambda x : character_analysis(x)) | model | StrOutputParser()

# combine analysis into final post
def combine_analysis(plot_analysis,character_analysis):
    return f"Plot_analysis:\n{plot_analysis}\n\n\nCharacter_analysis:\n{character_analysis}"

# create a combined chain using Langchain expression language (LCEL)
chain = (
    summary_template
    | model
    | StrOutputParser()
    | RunnableParallel(branches = {"plot":plot_branch_chain,"character":characters_branch_chain})
    | RunnableLambda(lambda x : combine_analysis(x["branches"]["plot"],x["branches"]["character"]))
)

result = chain.invoke({"movie_name":"Avengers Endgame"})

print(result)