import uuid
import io
import pypdf
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile, File, Form, Depends, BackgroundTasks
from pydantic import BaseModel
from qdrant_client import models as qdrant_models
from sqlalchemy.orm import Session

from app.db.qdrant import client
from app.services.llm import generate_rag_answer 
from app.services.evaluator import run_evaluation  # Background evaluation task

# --- IMPORTS FOR RERANKING & FAST-EMBED ---
from flashrank import Ranker, RerankRequest
from fastembed import TextEmbedding, SparseTextEmbedding

from app.db.postgres import engine, Base, get_db
from app.db import models

# --- CONFIGURATION ---
COLLECTION_NAME = "knowledge_hub"
DENSE_MODEL_NAME = "BAAI/bge-small-en-v1.5"
SPARSE_MODEL_NAME = "prithivida/Splade_PP_en_v1"

# Initialize FastEmbed Models for Hybrid Search
dense_model = TextEmbedding(model_name=DENSE_MODEL_NAME)
sparse_model = SparseTextEmbedding(model_name=SPARSE_MODEL_NAME)

# Initialize the FlashRank model
ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="./models")

app = FastAPI(title="Enterprise Knowledge Hub API")

# Create all PostgreSQL tables in Neon
Base.metadata.create_all(bind=engine)


# --- HELPER FUNCTION: TEXT CHUNKING ---
def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> list[str]:
    """Splits text into smaller overlapping chunks to avoid token truncation."""
    chunks = []
    start = 0
    text_length = len(text)
    
    while start < text_length:
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
        
    return chunks

# --- HELPER FUNCTION: SETUP HYBRID COLLECTION ---
def setup_collection(force_recreate: bool = False):
    """Recreates or creates the Qdrant collection with Hybrid Search config."""
    if force_recreate and client.collection_exists(collection_name=COLLECTION_NAME):
        client.delete_collection(collection_name=COLLECTION_NAME)
        
    if not client.collection_exists(collection_name=COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config={
                "dense": qdrant_models.VectorParams(
                    size=384,  # bge-small-en vector dimension
                    distance=qdrant_models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": qdrant_models.SparseVectorParams(
                    modifier=qdrant_models.Modifier.IDF
                )
            }
        )

# Reset collection schema on boot to purge old layout if required
setup_collection(force_recreate=False)


# --- DATA MODELS ---

class Document(BaseModel):
    text: str
    metadata: dict = {}

class SearchRequest(BaseModel):
    query: str
    limit: int = 3  
    department: str | None = None  

class AskRequest(BaseModel):
    query: str
    limit: int = 3
    department: str | None = None  


# --- HELPER FUNCTION: UPSERT POINTS ---
def upsert_to_qdrant(texts: list[str], metadatas: list[dict]):
    """Generates embeddings and upserts to Qdrant securely."""
    dense_embeddings = list(dense_model.embed(texts))
    sparse_embeddings = list(sparse_model.embed(texts))
    
    points = []
    for i in range(len(texts)):
        points.append(
            qdrant_models.PointStruct(
                id=str(uuid.uuid4()),
                payload={
                    "text": texts[i], 
                    **metadatas[i]
                },
                vector={
                    "dense": dense_embeddings[i].tolist(),
                    "sparse": qdrant_models.SparseVector(
                        indices=sparse_embeddings[i].indices.tolist(),
                        values=sparse_embeddings[i].values.tolist()
                    )
                }
            )
        )
    
    client.upsert(
        collection_name=COLLECTION_NAME,
        points=points
    )


# --- ENDPOINTS ---

@app.post("/ingest")
async def ingest_document(doc: Document):
    try:
        upsert_to_qdrant([doc.text], [doc.metadata])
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
    try:
        contents = await file.read()
        chunks = []

        if file.filename.endswith(".pdf"):
            pdf_reader = pypdf.PdfReader(io.BytesIO(contents))
            for page_num, page in enumerate(pdf_reader.pages):
                full_page_text = page.extract_text() or ""
                
                if full_page_text.strip():
                    # Break the page into smaller pieces
                    page_chunks = chunk_text(full_page_text)
                    
                    for chunk_index, chunk_str in enumerate(page_chunks):
                        chunks.append({
                            "text": chunk_str,
                            "metadata": {
                                "source": file.filename,
                                "page": page_num + 1,
                                "chunk_id": chunk_index, # Keep track of the piece
                                "department": department or "General"
                            }
                        })

        elif file.filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(contents))
            for index, row in df.iterrows():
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

        valid_chunks = [chunk for chunk in chunks if chunk["text"]]
        if not valid_chunks:
            return {"status": "warning", "message": "File contained only empty text."}

        texts = [chunk["text"] for chunk in valid_chunks]
        metadatas = [chunk["metadata"] for chunk in valid_chunks]

        # Secure upsert with named vectors
        upsert_to_qdrant(texts, metadatas)

        return {
            "status": "success",
            "message": f"Successfully vectorized (Hybrid) and stored {len(valid_chunks)} chunks from '{file.filename}'!",
            "total_chunks": len(valid_chunks)
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File processing failed: {str(e)}")


@app.post("/search")
async def search_documents(req: SearchRequest):
    try:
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
        
        # 1. Embed Query
        query_dense = list(dense_model.query_embed(req.query))[0]
        query_sparse = list(sparse_model.query_embed(req.query))[0]

        # 2. Fetch initial candidates via Hybrid Prefetch + RRF Fusion
        search_results = client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                qdrant_models.Prefetch(
                    query=query_dense.tolist(),
                    using="dense",
                    limit=15
                ),
                qdrant_models.Prefetch(
                    query=qdrant_models.SparseVector(
                        indices=query_sparse.indices.tolist(),
                        values=query_sparse.values.tolist()
                    ),
                    using="sparse",
                    limit=15
                )
            ],
            query=qdrant_models.FusionQuery(fusion=qdrant_models.Fusion.RRF),
            query_filter=query_filter,
            limit=15 
        ).points
        
        # 3. Format candidates for FlashRank
        passages = []
        for i, hit in enumerate(search_results):
            text = hit.payload.get("text", "")
            if text:
                passages.append({
                    "id": i,
                    "text": text,
                    "meta": hit.payload
                })
        
        if not passages:
            return {"status": "success", "results": []}

        # 4. Rerank candidates
        rerank_request = RerankRequest(query=req.query, passages=passages)
        reranked_results = ranker.rerank(rerank_request)

        # 5. Slice top-K results
        final_results = reranked_results[:req.limit]
            
        return {
            "status": "success",
            "results": final_results
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search failed: {str(e)}")


@app.post("/ask")
async def ask_question(
    req: AskRequest, 
    background_tasks: BackgroundTasks, 
    db: Session = Depends(get_db)
):
    try:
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

        # 1. Embed Query
        query_dense = list(dense_model.query_embed(req.query))[0]
        query_sparse = list(sparse_model.query_embed(req.query))[0]

        # 2. Broad Hybrid Search Retrieval
        search_results = client.query_points(
            collection_name=COLLECTION_NAME,
            prefetch=[
                qdrant_models.Prefetch(
                    query=query_dense.tolist(),
                    using="dense",
                    limit=15
                ),
                qdrant_models.Prefetch(
                    query=qdrant_models.SparseVector(
                        indices=query_sparse.indices.tolist(),
                        values=query_sparse.values.tolist()
                    ),
                    using="sparse",
                    limit=15
                )
            ],
            query=qdrant_models.FusionQuery(fusion=qdrant_models.Fusion.RRF),
            query_filter=query_filter,
            limit=15
        ).points

        # 3. Prepare for FlashRank
        passages = []
        for i, hit in enumerate(search_results):
            text = hit.payload.get("text", "")
            if text:
                passages.append({
                    "id": i,
                    "text": text,
                    "meta": hit.payload
                })

        if not passages:
            return {
                "status": "success",
                "answer": "I couldn't find any relevant documents in the knowledge base to answer your question.",
                "sources": []
            }

        # 4. Rerank 
        rerank_request = RerankRequest(query=req.query, passages=passages)
        reranked_results = ranker.rerank(rerank_request)

        # 5. Extract top context and metadata
        top_results = reranked_results[:req.limit]
        retrieved_texts = [hit["text"] for hit in top_results]
        sources = [hit["meta"] for hit in top_results]

        # 6. Generate answer
        answer = generate_rag_answer(query=req.query, retrieved_texts=retrieved_texts)

        # 7. Log query and answer to PostgreSQL (Neon)
        new_log = models.QueryLog(
            user_query=req.query,
            llm_answer=answer,
            department=req.department or "General"
        )
        db.add(new_log)
        db.commit()
        db.refresh(new_log)

        # 8. Trigger evaluation asynchronously in the background
        background_tasks.add_task(
            run_evaluation,
            log_id=new_log.id,
            question=req.query,
            answer=answer,
            contexts=retrieved_texts
        )

        return {
            "status": "success",
            "log_id": new_log.id,
            "question": req.query,
            "answer": answer,
            "sources": sources
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ask endpoint failed: {str(e)}")


# --- NEW: EVALUATION LOG RETRIEVAL ENDPOINT ---

@app.get("/logs/{log_id}")
async def get_evaluation_log(log_id: int, db: Session = Depends(get_db)):
    """Fetches logged query details and background evaluation scores from Neon DB."""
    log_entry = db.query(models.QueryLog).filter(models.QueryLog.id == log_id).first()
    
    if not log_entry:
        raise HTTPException(status_code=404, detail=f"Log with ID {log_id} not found.")
    
    # Verify if evaluation metrics have been calculated by the background task
    faith_score = getattr(log_entry, "faithfulness_score", None)
    relevancy_score = getattr(log_entry, "relevance_score", None) # <-- Fixed attribute name
    
    is_evaluated = faith_score is not None
    
    return {
        "log_id": log_entry.id,
        "query": log_entry.user_query,
        "answer": log_entry.llm_answer,
        "department": log_entry.department,
        "faithfulness_score": faith_score,
        "answer_relevancy_score": relevancy_score,
        "status": "Evaluated" if is_evaluated else "Pending Background Evaluation"
    }