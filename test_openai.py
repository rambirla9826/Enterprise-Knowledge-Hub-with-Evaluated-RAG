from app.services.llm import get_embedding

print("Testing OpenAI embedding generation...")

try:
    # We will pass a simple test sentence to the AI
    test_text = "Building a cloud-first Enterprise Knowledge Hub."
    vector = get_embedding(test_text)
    
    print(f"✅ Success! Generated a mathematical vector.")
    print(f"The vector has exactly {len(vector)} dimensions (should be 1536).")
    print(f"Here is a tiny peek at the first 3 numbers in the vector: {vector[:3]}")

except Exception as e:
    print(f"\n❌ Connection failed. Error: {e}")