import os
import pandas as pd
import sys
import types

# --- QUICK FIX FOR RAGAS BUG ---
# Ragas crashes looking for an old VertexAI module. 
# We inject a fake empty module so it loads successfully.
dummy_chat = types.ModuleType("langchain_community.chat_models.vertexai")
dummy_chat.ChatVertexAI = type("ChatVertexAI", (object,), {})
sys.modules["langchain_community.chat_models.vertexai"] = dummy_chat
# -------------------------------

from ragas import evaluate, EvaluationDataset
from ragas.metrics import Faithfulness, ResponseRelevancy, ContextPrecision

# Import your existing backend logic
from app.db.qdrant import client
from app.services.llm import generate_rag_answer 
from flashrank import Ranker, RerankRequest

from langchain_google_genai import ChatGoogleGenerativeAI
from ragas.llms import LangchainLLMWrapper

# Ensure your API key is set
# os.environ["GOOGLE_API_KEY"] = "your_google_api_key"

def run_evaluation(question: str):
    print(f"🔍 Processing query: '{question}'...")

    # 1. Hybrid Retrieval (Qdrant)
    ranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="./models")
    search_results = client.query(
        collection_name="knowledge_hub",
        query_text=question,
        limit=15
    )

    # Prepare for reranking
    passages = [{"id": i, "text": hit.document, "meta": hit.metadata} for i, hit in enumerate(search_results) if hit.document]

    # 2. Reranking (FlashRank)
    rerank_request = RerankRequest(query=question, passages=passages)
    reranked_results = ranker.rerank(rerank_request)
    
    # Take top 3
    top_results = reranked_results[:3]
    retrieved_texts = [hit["text"] for hit in top_results]

    # 3. Generation (Gemini)
    answer = generate_rag_answer(query=question, retrieved_texts=retrieved_texts)

    # 4. Prepare Dataset for Ragas
    # Ragas now requires data in a list of dictionaries converted into an EvaluationDataset
    data = [{
        "user_input": question, 
        "retrieved_contexts": retrieved_texts, 
        "response": answer 
    }]
    dataset = EvaluationDataset.from_list(data)

    # Initialize the "Judge" LLM for Ragas metrics
    eval_llm = ChatGoogleGenerativeAI(model="gemini-1.5-flash")
    ragas_llm = LangchainLLMWrapper(eval_llm)

    # Initialize metrics with the LLM wrapper
    metrics = [
        Faithfulness(llm=ragas_llm),
        ResponseRelevancy(llm=ragas_llm),
        ContextPrecision(llm=ragas_llm) # Note: Context Precision usually requires a 'reference' (ground truth) string in the dataset. If it fails, remove this metric for reference-free eval.
    ]

    # 5. Execute Evaluation
    print("⚖️ Running Ragas Evaluation Metrics...")
    results = evaluate(
        dataset=dataset,
        metrics=metrics
    )

    # Convert results to a pandas DataFrame for easy reading
    df = results.to_pandas()
    print("\n=== 📊 Evaluation Results ===")
    print(df.to_markdown())
    
    return results

if __name__ == "__main__":
    # Test it with a real question related to your uploaded documents
    run_evaluation("What are the key requirements outlined in the document?")
    input("Press Enter to exit...")