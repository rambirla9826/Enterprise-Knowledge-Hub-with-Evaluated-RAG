import uuid
import io
import pypdf
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from qdrant_client import models as qdrant_models

from app.db.qdrant import client
from app.services.llm import generate_rag_answer  # get_embedding removed (FastEmbed handles it)

# --- HYBRID SEARCH CONFIGURATION ---
# Configure Qdrant Client to use FastEmbed for both Dense (Semantic) and Sparse (Keyword) models
client.set_model("sentence-transformers/all-MiniLM-L6-v2")
client.set_sparse_model("Qdrant/bm25")

app = FastAPI(title="Enterprise Knowledge Hub API")

# --- DATA MODELS ---

# For ingesting raw JSON text
class Document(BaseModel):
    text: str
    metadata: dict = {}

# For searching documents
class SearchRequest(BaseModel):
    query: str
    limit: int = 3  # Return top 3 results by default
    department: str | None = None  # Optional metadata filter

# For asking questions (RAG)
class AskRequest(BaseModel):
    query: str
    limit: int = 3
    department: str | None = None  # Optional metadata filter


# --- ENDPOINTS ---

@app.post("/ingest")
async def ingest_document(doc: Document):
    """
    Takes raw text, converts it to dense and sparse vectors via FastEmbed, 
    and saves it to Qdrant Cloud.
    """
    try:
        # client.add() automatically generates dense and sparse embeddings
        client.add(
            collection_name="knowledge_hub",
            documents=[doc.text],
            metadata=[doc.metadata]
        )
        
        return {
            "status": "success",
            "message": "Document embedded (Hybrid) and stored successfully!"
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post("/upload")
async def upload_file(
    file: UploadFile = File(...),
    department: str | None = Form(None)
):
    """
    Accepts PDF or CSV files, extracts text page-by-page or row-by-row,
    generates hybrid embeddings, and adds them into Qdrant.
    """
    try:
        contents = await file.read()
        chunks = []

        # 1. Parse PDF Files
        if file.filename.endswith(".pdf"):
            pdf_reader = pypdf.PdfReader(io.BytesIO(contents))
            for page_num, page in enumerate(pdf_reader.pages):
                text = page.extract_text()
                if text and text.strip():
                    chunks.append({
                        "text": text,
                        "metadata": {
                            "source": file.filename,
                            "page": page_num + 1,
                            "department": department or "General"
                        }
                    })

        # 2. Parse CSV Files
        elif file.filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(contents))
            for index, row in df.iterrows():
                # Format each row into key-value pairs
                row_str = " | ".join([f"{col}: {val}" for col, val in row.items() if pd.notna(val)])
                if row_str.strip():
                    chunks.append({
                        "text": row_str,
                        "metadata": {
                            "source": file.filename,
                            "row": index + 1,
                            "department": department or "General"
                        }
                    })
        else:
            raise HTTPException(status_code=400, detail="Unsupported file format. Please upload PDF or CSV.")

        if not chunks:
            return {"status": "warning", "message": "No readable text found in file."}

        # 3. Separate text and metadata for Qdrant client.add()
        texts = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]

        # 4. Add all chunks into Qdrant (Auto-generates Hybrid Vectors)
        client.add(
            collection_name="knowledge_hub",
            documents=texts,
            metadata=metadatas
        )

        return {
            "status": "success",
            "message": f"Successfully vectorized (Hybrid) and stored {len(chunks)} chunks from '{file.filename}'!",
            "total_chunks": len(chunks)
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File processing failed: {str(e)}")


@app.post("/search")
async def search_documents(req: SearchRequest):
    """
    Takes a user's question, embeds it natively, and finds the 
    most relevant documents in the Qdrant database using RRF Hybrid Search.
    """
    try:
        # 1. Prepare metadata filter if provided
        query_filter = None
        if req.department:
            query_filter = qdrant_models.Filter(
                must=[
                    qdrant_models.FieldCondition(
                        key="department",
                        match=qdrant_models.MatchValue(value=req.department)
                    )
                ]
            )
        
        # 2. Perform a Hybrid similarity search (client.query handles RRF automatically)
        search_results = client.query(
            collection_name="knowledge_hub",
            query_text=req.query,
            query_filter=query_filter,
            limit=req.limit
        )
        
        # 3. Format the results into a clean, readable list
        formatted_results = []
        for hit in search_results:
            # QueryResponse objects use .document and .metadata directly
            formatted_results.append({
                "score": hit.score,  
                "text": hit.document,
                "metadata": {k: v for k, v in hit.metadata.items() if k != "document"}
            })
            
        return {
            "status": "success",
            "results": formatted_results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.post("/ask")
async def ask_question(req: AskRequest):
    """
    Retrieves relevant documents using Hybrid Search and uses 
    Gemini to generate a natural language response.
    """
    try:
        # 1. Prepare metadata filter if provided
        query_filter = None
        if req.department:
            query_filter = qdrant_models.Filter(
                must=[
                    qdrant_models.FieldCondition(
                        key="department",
                        match=qdrant_models.MatchValue(value=req.department)
                    )
                ]
            )

        # 2. Search Qdrant for matching documents using Hybrid Search
        search_results = client.query(
            collection_name="knowledge_hub",
            query_text=req.query,
            query_filter=query_filter,
            limit=req.limit
        )

        # 3. Extract text payloads and metadata citations
        retrieved_texts = []
        sources = []
        for hit in search_results:
            # QueryResponse objects use .document and .metadata directly
            text = hit.document
            if text:
                retrieved_texts.append(text)
                sources.append({k: v for k, v in hit.metadata.items() if k != "document"})

        if not retrieved_texts:
            return {
                "status": "success",
                "answer": "I couldn't find any relevant documents in the knowledge base to answer your question.",
                "sources": []
            }

        # 4. Generate conversational answer with Gemini
        answer = generate_rag_answer(query=req.query, retrieved_texts=retrieved_texts)

        return {
            "status": "success",
            "question": req.query,
            "answer": answer,
            "sources": sources
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ask endpoint failed: {str(e)}")