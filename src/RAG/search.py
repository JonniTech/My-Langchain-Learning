import os
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_mistralai import ChatMistralAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import asyncio
import edge_tts
from dotenv import load_dotenv
load_dotenv()

current_dir = os.path.dirname(os.path.abspath(__file__))
persistent_directory = os.path.join(current_dir,"db","chroma_db")

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en")

# Load the existing vector store with the existing embedding function
db = Chroma(persist_directory=persistent_directory,embedding_function=embeddings)

# user question
query = "I like that company, but i dont know much about it and even its CEO?"

# create a retriever
retriever = db.as_retriever(
    search_type="similarity_score_threshold",
    search_kwargs={"k":3,"score_threshold":0.5}
)

# retrieve relevant chunks based on a user question
relevant_chunks = retriever.invoke(query)

# template
template = ChatPromptTemplate.from_messages(
    [
        ("system",'Your a Tervus company customer care and general assistant'),
        ("human","Answer the following question:{question} based from these provided docs only:{relevant_chunks} briefly , ensure accuracy ,but dont say the source of information , make people feel like you answer on your own but not, and if the answer is not available in the chunks provided tell peoples your not sure and influence them to come to Company offices for more information")
    ]
)

model = ChatMistralAI(model_name="mistral-small-2402")

chain = template | model | StrOutputParser()

result = chain.invoke({"question":query,"relevant_chunks":relevant_chunks})

print(result)

async def main():
    voice = "en-US-EvelynMultilingualNeural"
    # voice = "en-US-SaraNeural"
    output_file = "rag_voice.mp3"


    communicate = edge_tts.Communicate(result, voice, rate="+20%")
    await communicate.save(output_file)
    print("Audio generated and saved to", output_file)
    os.system(f"mpg123 {output_file}")

asyncio.run(main())
