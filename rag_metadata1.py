import os 


from langchain_chroma import Chroma
from langchain_cohere import CohereEmbeddings
from langchain_cohere import ChatCohere
from langchain.schema import HumanMessage, SystemMessage

from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    
    cohere_api_key: str
    
    
    class Config:
        env_file = ".env"
        extra = "ignore"
        
settings = Settings()
print("Api_keys loaded successfully")


# define the persistent directory
current_dir = os.path.dirname(os.path.abspath(__file__))
db_dir = os.path.join(current_dir,"db")
persistent_directory = os.path.join(current_dir, "db","chroma_db_with_metadata")

# define the embedding model
embedding_model = CohereEmbeddings(
    model = "embed-english-v3.0", 
    cohere_api_key = settings.cohere_api_key
)


# load the existing vector store with the embedding model
db = Chroma(
    persist_directory = persistent_directory,
    embedding_function = embedding_model
)

# Define the user's query
query = "what are the skills packialakshmi?"

retriever = db.as_retriever(
    search_type = "similarity_score_threshold",
    search_kwargs = {"k": 3, "score_threshold": 0.3},
)

relevant_docs = retriever.invoke(query)

# Display the relevant results with Matadata
print("\n --Relevant Documents--")
for i, doc in enumerate(relevant_docs, 1):
    print(f"Document {i}:\n{doc.page_content}\n")
    print(f"Source: {doc.metadata['source']}\n")
        