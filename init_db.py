from qdrant_client.http.models import Distance, VectorParams
from app.db.qdrant import client

COLLECTION_NAME = "knowledge_hub"

def initialize_database():
    print(f"Checking if collection '{COLLECTION_NAME}' exists...")
    
    # Get all current collections
    existing_collections = client.get_collections().collections
    collection_names = [col.name for col in existing_collections]

    if COLLECTION_NAME in collection_names:
        print(f"✅ Collection '{COLLECTION_NAME}' already exists. We are good to go!")
    else:
        print(f"Creating collection '{COLLECTION_NAME}'...")
        # Create the collection configured for OpenAI's 1536-dimensional vectors
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=1536, 
                distance=Distance.COSINE
            )
        )
        print(f"✅ Collection '{COLLECTION_NAME}' successfully created!")

if __name__ == "__main__":
    initialize_database()