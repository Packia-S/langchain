import os

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain_community.vectorstores import Chroma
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
text_dir = os.path.join(current_dir,"document")
db_dir = os.path.join(current_dir,"db")
persistent_directory = os.path.join(db_dir, "chroma_db_with_metadata")


# check chroma vector store already eclsxists
if not os.path.exists(persistent_directory):
    print("Persistent Directory does not exists...Initialize vector store")
    
    # text file exists
    if not os.path.exists(text_dir):
        raise FileNotFoundError(
            f"The directory {text_dir} does not exist. Check the path"
        )
    
    # list all text files in the directory   
    text_files = [f for f in os.listdir(text_dir) if f.endswith(".txt")]
    
    # Read the text content from each files and store it with metadata
    documents = []
    for text_file in text_files:
        file_path = os.path.join(text_dir, text_file)
        # read the text content from the file
        loader =  TextLoader(file_path)
        text_docs = loader.load()
        for doc in text_docs:
            # Add metadata to each document indicating iys source
            doc.metadata = {"source": text_file}
            documents.append(doc)
    
    # Split the document from the file           
    text_splitter = CharacterTextSplitter(chunk_size =1000, chunk_overlap=100)
    docs = text_splitter.split_documents(documents)
    
    # Display information about the split documents
    print ("\n ---Document chunks Information ---")
    print(f"Number of document chunks: {len(docs)}")
    # print(f"Sample Chunks:\n{docs[0].page_content}")
     
  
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
    
    

