import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient, models
from qdrant_client.models import PointStruct, VectorParams, Distance, PayloadSchemaType
from fastembed import TextEmbedding, SparseTextEmbedding

# Load environment variables
load_dotenv()

def ingest_documents():
    # 1. Initialize Client
    client = QdrantClient(
        url=os.getenv("QDRANT_URL"),
        api_key=os.getenv("QDRANT_API_KEY")
    )
    
    # 2. Embedding Models Setup (Dense & Sparse)
    print("Loading embedding models...")
    dense_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    sparse_model = SparseTextEmbedding(model_name="prithivida/Splade_PP_en_v1")

    # 3. Load Sample Text
    with open("sample_data.txt", "r", encoding="utf-8") as file:
        text_content = file.read()

    print("Generating embeddings...")
    dense_vec = list(dense_model.embed([text_content]))[0]
    sparse_vec = list(sparse_model.embed([text_content]))[0]

    # 4. Recreate collection for both dense and sparse vectors
    print("Recreating collection configured for 'dense' and 'sparse' vectors...")
    client.recreate_collection(
        collection_name="knowledge_hub",
        vectors_config={
            "dense": VectorParams(size=len(dense_vec), distance=Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams() 
        }
    )

    # 5. Create payload index for metadata filtering
    print("Creating payload index for 'department'...")
    client.create_payload_index(
        collection_name="knowledge_hub",
        field_name="department",
        field_schema=PayloadSchemaType.KEYWORD,
    )

    # 6. Upsert point with both vectors
    print("Uploading document to Qdrant...")
    client.upsert(
        collection_name="knowledge_hub",
        points=[
            PointStruct(
                id=1,
                vector={
                    "dense": dense_vec.tolist(),
                    "sparse": models.SparseVector(
                        indices=sparse_vec.indices.tolist(),
                        values=sparse_vec.values.tolist()
                    )
                },
                payload={
                    "text": text_content, 
                    "department": "General", 
                    "source": "sample_data.txt"
                }
            )
        ]
    )
    
    print("Upload complete! Qdrant collection and indexes are fully configured.")

if __name__ == "__main__":
    ingest_documents()