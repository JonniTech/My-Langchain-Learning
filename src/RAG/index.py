from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_chroma import Chroma
import os

# Define a directory contains a text file and a persistent directory
current_dir = os.path.dirname(os.path.abspath(__file__))
file_path = os.path.join(current_dir,"documents","company.txt")
persistent_directory = os.path.join(current_dir,"db","chroma_db")

# check if the vector store already exists
if not os.path.exists(persistent_directory):
    print("Persistent directory does not exist. Initializing vector store...")

    #Ensure the text file exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            print(f"The file {file_path} does not exists . Please check the path.")
        )
    
    #read the text content from the file
    loader =  TextLoader(file_path=file_path)
    documents = loader.load()

    #split the document into chunks
    splitter = CharacterTextSplitter(chunk_size=1000,chunk_overlap=50)
    docs = splitter.split_documents(documents=documents)

    # Display information about the split documents
    print("\n--- Document Chunks Information ---")
    print(f"Number of document chunks: {len(docs)}")
    print(f"Sample chunk:\n{docs[0].page_content}\n\n")

    # create embeddings
    print("Creating embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en")
    print("\nFinished creating embeddings....\n")

    #create a vector store a persist it automatically
    print("\nCreating a vector store....\n")
    db = Chroma.from_documents(docs,embedding=embeddings,persist_directory=persistent_directory)
    print("\nFinished creating a vector store ....\n")

else:
    print("A vector store already exists , no need to initialize!!")