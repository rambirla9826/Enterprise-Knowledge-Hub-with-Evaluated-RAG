import uuid
import io
import pypdf
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from qdrant_client.http.models import PointStruct, Filter, FieldCondition, MatchValue

from app.db.qdrant import client
from app.services.llm import get_embedding, generate_rag_answer  # Updated import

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
    Takes raw text, converts it to a vector via Gemini, 
    and saves it to Qdrant Cloud.
    """
    try:
        vector = get_embedding(doc.text)
        doc_id = str(uuid.uuid4())
        
        client.upsert(
            collection_name="knowledge_hub",
            points=[
                PointStruct(
                    id=doc_id,
                    vector=vector,
                    payload={"text": doc.text, **doc.metadata}
                )
            ]
        )
        
        return {
            "status": "success",
            "message": "Document embedded and stored successfully!",
            "document_id": doc_id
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
    generates embeddings, and upserts them into Qdrant.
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

        # 3. Vectorize and prepare points for Qdrant
        points = []
        for chunk in chunks:
            vector = get_embedding(chunk["text"])
            doc_id = str(uuid.uuid4())
            points.append(
                PointStruct(
                    id=doc_id,
                    vector=vector,
                    payload={"text": chunk["text"], **chunk["metadata"]}
                )
            )

        # 4. Upsert all chunks into Qdrant
        client.upsert(
            collection_name="knowledge_hub",
            points=points
        )

        return {
            "status": "success",
            "message": f"Successfully vectorized and stored {len(chunks)} chunks from '{file.filename}'!",
            "total_chunks": len(chunks)
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File processing failed: {str(e)}")


@app.post("/search")
async def search_documents(req: SearchRequest):
    """
    Takes a user's question, embeds it, and finds the 
    most relevant documents in the Qdrant database.
    """
    try:
        # 1. Convert the user's question into a mathematical vector
        query_vector = get_embedding(req.query)
        
        # 2. Prepare metadata filter if provided
        query_filter = None
        if req.department:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="department",
                        match=MatchValue(value=req.department)
                    )
                ]
            )
        
        # 3. Perform a similarity search in Qdrant
        search_results = client.query_points(
            collection_name="knowledge_hub",
            query=query_vector,
            query_filter=query_filter,
            limit=req.limit
        ).points
        
        # 4. Format the results into a clean, readable list
        formatted_results = []
        for hit in search_results:
            formatted_results.append({
                "score": hit.score,  # Higher score = better match
                "text": hit.payload.get("text", ""),
                "metadata": {k: v for k, v in hit.payload.items() if k != "text"}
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
    Retrieves relevant documents from Qdrant and uses 
    Gemini to generate a natural language response.
    """
    try:
        # 1. Convert the user's question into a vector
        query_vector = get_embedding(req.query)

        # 2. Prepare metadata filter if provided
        query_filter = None
        if req.department:
            query_filter = Filter(
                must=[
                    FieldCondition(
                        key="department",
                        match=MatchValue(value=req.department)
                    )
                ]
            )

        # 3. Search Qdrant for matching documents
        search_results = client.query_points(
            collection_name="knowledge_hub",
            query=query_vector,
            query_filter=query_filter,
            limit=req.limit
        ).points

        # 4. Extract text payloads and metadata citations
        retrieved_texts = []
        sources = []
        for hit in search_results:
            text = hit.payload.get("text", "")
            if text:
                retrieved_texts.append(text)
                sources.append({k: v for k, v in hit.payload.items() if k != "text"})

        if not retrieved_texts:
            return {
                "status": "success",
                "answer": "I couldn't find any relevant documents in the knowledge base to answer your question.",
                "sources": []
            }

        # 5. Generate conversational answer with Gemini
        answer = generate_rag_answer(query=req.query, retrieved_texts=retrieved_texts)

        return {
            "status": "success",
            "question": req.query,
            "answer": answer,
            "sources": sources
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ask endpoint failed: {str(e)}")