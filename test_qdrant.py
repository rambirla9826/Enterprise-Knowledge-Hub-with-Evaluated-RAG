from qdrant_client import QdrantClient, models

client = QdrantClient(url="http://localhost:6333") # Or your Qdrant URL
collection_name = "knowledge_base"

# Create a collection with BOTH dense and sparse vectors
client.create_collection(
    collection_name=collection_name,
    vectors_config={
        "dense": models.VectorParams(
            distance=models.Distance.COSINE,
            size=384, # Adjust this to match your dense model size (e.g., all-MiniLM-L6-v2)
        ),
    },
    sparse_vectors_config={
        "sparse": models.SparseVectorParams(
            modifier=models.Modifier.IDF
        )
    }
)
print("Hybrid collection created!")