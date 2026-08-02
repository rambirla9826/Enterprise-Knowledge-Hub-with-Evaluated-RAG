import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import PayloadSchemaType

# Load environment variables
load_dotenv()

# Initialize Client
client = QdrantClient(
    url=os.getenv("QDRANT_URL"),
    api_key=os.getenv("QDRANT_API_KEY")
)

# Create the payload index for the 'department' field
print("Creating index for 'department'...")
client.create_payload_index(
    collection_name="knowledge_hub",
    field_name="department",
    field_schema=PayloadSchemaType.KEYWORD,
)

print("Index created successfully!")