import os

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_chroma import Chroma
from langchain_cohere import CohereEmbeddings
from dotenv import load_dotenv

from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    
    cohere_api_key: str
    
    
    class Config:
        env_file = ".env"
        extra = "ignore"
        
settings = Settings()
print("Api_keys loaded successfully")

load_dotenv()
API_KEY = os.getenv("COHERE_API_KEY")

# dir containing the text file and the presistent directory
current_dir = os.path.dirname(os.path.abspath(__file__))
file_path= os.path.join(current_dir,"vrtech.txt")
persistent_directory = os.path.join(current_dir, "db", "chroma_db")


# check chroma vector store already exists
if not os.path.exists(persistent_directory):
    print("Persistent Directory does not exists...Initialize vector store")
    
    # text file exists
    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"The directory {file_path} does not exist. Check the path"
        )
        

    # read the text content from the file
    loader =  TextLoader(file_path)
    documents = loader.load()
    
    # Split the document from the file           
    text_splitter = CharacterTextSplitter(chunk_size =1000, chunk_overlap=100)
    docs = text_splitter.split_documents(documents)
    
    # Display information about the split documents
    print ("\n ---Document chunks Information ---")
    print(f"Number of document chunks: {len(docs)}")
    print(f"Sample Chunks:\n{docs[0].page_content}")
     
  
    embeddings = CohereEmbeddings(
    model = "embed-english-v3.0", 
    cohere_api_key = settings.cohere_api_key
    )
    
    print("\n ---Finished Creating Embedding---")
    

    # Create Vector store and persist it automatically
    print("\n ---- creating Vector Store----")   
    db = Chroma.from_documents(
        docs,embeddings, persist_directory=persistent_directory
    )
      
    print("\n ---finish creating and pd vectore store---")
else:
    print("vector store already exists")
    
    

