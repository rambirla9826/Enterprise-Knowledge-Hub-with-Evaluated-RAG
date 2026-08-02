from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams
import os
from dotenv import load_dotenv

# Load the keys from your .env file
load_dotenv()

# Fetch the variables 
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

# Initialize the cloud client
client = QdrantClient(
    url=QDRANT_URL, 
    api_key=QDRANT_API_KEY
)

COLLECTION_NAME = "knowledge_hub"
VECTOR_NAME = "fast-bge-small-en" 

def initialize_database():
    print(f"Checking if collection '{COLLECTION_NAME}' exists...")
    
    existing_collections = client.get_collections().collections
    collection_names = [col.name for col in existing_collections]

    if COLLECTION_NAME in collection_names:
        print(f"Collection '{COLLECTION_NAME}' already exists. Recreating...")
        client.delete_collection(collection_name=COLLECTION_NAME)
        
    print(f"Creating collection '{COLLECTION_NAME}'...")
    
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            VECTOR_NAME: VectorParams(
                size=384, 
                distance=Distance.COSINE
            )
        }
    )
    print(f"✅ Collection '{COLLECTION_NAME}' successfully created with named vector '{VECTOR_NAME}'!")

if __name__ == "__main__":
    initialize_database()