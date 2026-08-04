import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Initialize the Google GenAI client
# It will automatically pick up your GEMINI_API_KEY from the .env file
client = genai.Client()

def get_embedding(text: str) -> list[float]:
    """
    Converts a string of text into a 1536-dimensional vector 
    using Google's gemini-embedding-001 model.
    """
    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=1536)
    )
    
    # Extract the embedding values
    return response.embeddings[0].values

def generate_rag_answer(query: str, retrieved_texts: list[str]) -> str:
    """
    Generates a conversational answer using Gemini based on the retrieved documents.
    """
    # 1. Combine all retrieved document texts into one large string
    context = "\n\n---\n\n".join(retrieved_texts)
    
    # 2. Construct the RAG Prompt
    prompt = f"""You are a highly professional Enterprise Knowledge Hub assistant.
    Use ONLY the following pieces of retrieved context to answer the user's question. 
    If the context does not contain the answer, politely state that you do not have that information.
    Do not use outside knowledge.

    Retrieved Context:
    {context}

    User Question: {query}
    
    Answer:"""

    # 3. Call the Gemini text model to generate the response
    response = client.models.generate_content(
        model='gemini-3.5-flash-lite', 
        contents=prompt
    )
    
    return response.text