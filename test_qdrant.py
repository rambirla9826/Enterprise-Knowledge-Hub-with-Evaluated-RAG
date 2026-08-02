import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient

# Load the keys from your .env file
load_dotenv()

print("Attempting to connect to Qdrant Cloud...")

try:
    # Connect to the cloud database
    client = QdrantClient(
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_API_KEY")
    )
    
    # Fetch the list of collections (tables) to prove it works
    collections = client.get_collections()
    print("\n✅ Success! Connected to Qdrant Cloud perfectly.")
    print(f"Current collections: {collections.collections}")
    
except Exception as e:
    print(f"\n❌ Connection failed. Error: {e}")
    