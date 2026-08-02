import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http.models import PayloadSchemaType

load_dotenv()  # Load variables from your .env file

client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY")
)

# Create the keyword index for the 'department' field
client.create_payload_index(
    collection_name="knowledge_hub",
    field_name="department",
    field_schema=PayloadSchemaType.KEYWORD,
)

print("Index created successfully!")