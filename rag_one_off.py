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
query = "What are Nagarjun's skills?"

retriever = db.as_retriever(
    search_type = "similarity_score_threshold",
    search_kwargs = {"k": 2, "score_threshold": 0.3},
)

relevant_docs = retriever.invoke(query)

# # Display the relevant results with Matadata
# print("\n --Relevant Documents--")
# for i, doc in enumerate(relevant_docs, 1):
#     print(f"Document {i}:\n{doc.page_content}\n")
#     print(f"Source: {doc.metadata['source']}\n")
   
# Combine the query and the relevant document contents
combined_input = (
    "Here are some documents that might help answer the question: "
    + query
    + "\n\nRelevent Documents:\n"
    + "\n\n".join([doc.page_content for doc in relevant_docs])
    + "\n\nPlease provide a rough answer based only on the provided documents. If the answer is not found in the documents, respond with 'I'm not sure'."
)  

llm = ChatCohere(cohere_api_key = settings.cohere_api_key)

# Define the messages for the model
messages = [
    SystemMessage(content = "You are a helpful assistant."),
    HumanMessage(content = combined_input)
]

# invoke the model with the combined  input
result = llm.invoke(messages)

# Display the full result and content only
print("\n--- Generated Response ---")

#print(f"Full Result: {result}")

print(f"content only: {result.content}")