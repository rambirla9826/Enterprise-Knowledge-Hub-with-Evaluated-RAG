import os
import sys
import types
from datasets import Dataset
from sqlalchemy.orm import Session

# --- WORKAROUND FOR RAGAS BUG ---
# Create a dummy module to prevent the ChatVertexAI import crash
dummy_chat = types.ModuleType("langchain_community.chat_models.vertexai")
dummy_chat.ChatVertexAI = type("ChatVertexAI", (object,), {})
sys.modules["langchain_community.chat_models.vertexai"] = dummy_chat
# --------------------------------

from ragas import evaluate
from ragas.metrics import Faithfulness, AnswerRelevancy
from ragas.llms import llm_factory
from google import genai

from app.db.models import QueryLog
from app.db.postgres import SessionLocal

# Initialize Gemini for Ragas Evaluation using the new SDK
client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
evaluator_llm = llm_factory("gemini-2.0-flash", provider="google", client=client)

def run_evaluation(log_id: int, question: str, answer: str, contexts: list[str]):
    """Evaluates a RAG response in the background and updates PostgreSQL."""
    
    # Ragas requires a specific dataset format
    data = {
        "question": [question],
        "answer": [answer],
        "contexts": [contexts] # List of strings containing your Qdrant chunks
    }
    dataset = Dataset.from_dict(data)
    
    # Define the metrics we want to measure
    metrics = [
        Faithfulness(llm=evaluator_llm),
        AnswerRelevancy(llm=evaluator_llm)
    ]
    
    # Run the evaluation
    results = evaluate(dataset, metrics=metrics)
    
    # Connect to Neon and update the specific query log with the scores
    db: Session = SessionLocal()
    try:
        log_entry = db.query(QueryLog).filter(QueryLog.id == log_id).first()
        if log_entry:
            log_entry.faithfulness_score = results.get("faithfulness", 0.0)
            log_entry.relevance_score = results.get("answer_relevancy", 0.0)
            db.commit()
    finally:
        db.close()