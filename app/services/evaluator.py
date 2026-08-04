import math
import os
import sys
import types
import re
from datasets import Dataset
from sqlalchemy.orm import Session
from tenacity import retry, wait_random_exponential, stop_after_attempt, retry_if_exception
from google.api_core.exceptions import ResourceExhausted

# --- WORKAROUND FOR RAGAS BUG ---
dummy_chat = types.ModuleType("langchain_community.chat_models.vertexai")
dummy_chat.ChatVertexAI = type("ChatVertexAI", (object,), {})
sys.modules["langchain_community.chat_models.vertexai"] = dummy_chat
# --------------------------------

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatResult, ChatGeneration, LLMResult
from ragas import evaluate
from ragas.metrics import AnswerRelevancy, Faithfulness

from app.db.models import QueryLog
from app.db.postgres import SessionLocal

api_key = os.environ.get("GEMINI_API_KEY")

# --- FIX 1: ULTIMATE INTERCEPTION (Overrides all public/private generation methods) ---
class CleanJSONGemini(ChatGoogleGenerativeAI):
    def _clean_text(self, text: str) -> str:
        if not text: 
            return ""
        
        # 1. Strip markdown code blocks
        match = re.search(r'```(?:json)?\s*(.*?)\s*```', text, re.DOTALL | re.IGNORECASE)
        if match:
            text = match.group(1)
            
        # 2. Surgically extract from the first { or [ to the last } or ]
        start_obj, start_arr = text.find('{'), text.find('[')
        first_idx = min(i for i in [start_obj, start_arr] if i != -1) if (start_obj != -1 or start_arr != -1) else -1
        last_idx = max(text.rfind('}'), text.rfind(']'))
        
        if first_idx != -1 and last_idx != -1 and last_idx >= first_idx:
            return text[first_idx:last_idx+1].strip()
            
        return text.strip()
        
    def _clean_chat_result(self, result: ChatResult) -> ChatResult:
        for gen in result.generations:
            if isinstance(gen.message.content, str):
                cleaned = self._clean_text(gen.message.content)
                gen.message = AIMessage(content=cleaned, additional_kwargs=gen.message.additional_kwargs)
                gen.text = cleaned
        return result
        
    def _clean_llm_result(self, result: LLMResult) -> LLMResult:
        for gen_list in result.generations:
            for gen in gen_list:
                if hasattr(gen, 'message') and isinstance(gen.message.content, str):
                    cleaned = self._clean_text(gen.message.content)
                    gen.message = AIMessage(content=cleaned, additional_kwargs=gen.message.additional_kwargs)
                    gen.text = cleaned
                elif hasattr(gen, 'text') and isinstance(gen.text, str):
                    gen.text = self._clean_text(gen.text)
        return result

    # Intercept all Private pathways
    def _generate(self, *args, **kwargs) -> ChatResult:
        return self._clean_chat_result(super()._generate(*args, **kwargs))
        
    async def _agenerate(self, *args, **kwargs) -> ChatResult:
        return self._clean_chat_result(await super()._agenerate(*args, **kwargs))
        
    # Intercept all Public pipeline pathways (Ragas heavily uses these)
    def generate(self, *args, **kwargs) -> LLMResult:
        return self._clean_llm_result(super().generate(*args, **kwargs))
        
    async def agenerate(self, *args, **kwargs) -> LLMResult:
        return self._clean_llm_result(await super().agenerate(*args, **kwargs))
        
    def invoke(self, *args, **kwargs) -> AIMessage:
        res = super().invoke(*args, **kwargs)
        if isinstance(res, AIMessage) and isinstance(res.content, str):
            res.content = self._clean_text(res.content)
        return res
        
    async def ainvoke(self, *args, **kwargs) -> AIMessage:
        res = await super().ainvoke(*args, **kwargs)
        if isinstance(res, AIMessage) and isinstance(res.content, str):
            return AIMessage(content=self._clean_text(res.content), additional_kwargs=res.additional_kwargs)
        return res

# Initialize our ultra-locked-down wrapper
evaluator_llm = CleanJSONGemini(
    model="gemini-3.5-flash-lite", 
    google_api_key=api_key,
    temperature=0.0  
)

evaluator_embeddings = GoogleGenerativeAIEmbeddings(
    model="models/gemini-embedding-001",
    google_api_key=api_key
)

def _sanitize_score(val) -> float:
    if isinstance(val, list):
        val = val[0] if len(val) > 0 else 0.0
    if val is None:
        return 0.0
    try:
        f_val = float(val)
        if math.isnan(f_val):
            return 0.0
        return f_val
    except (ValueError, TypeError):
        return 0.0

def is_rate_limit(exception: Exception) -> bool:
    err_msg = str(exception).lower()
    return isinstance(exception, ResourceExhausted) or "429" in err_msg or "resource exhausted" in err_msg

@retry(
    retry=retry_if_exception(is_rate_limit),
    wait=wait_random_exponential(multiplier=5, max=60),
    stop=stop_after_attempt(5)
)
def _run_ragas_evaluate_with_retry(dataset, metrics):
    return evaluate(dataset, metrics=metrics)

def run_evaluation(log_id: int, question: str, answer: str, contexts: list[str]):
    data = {
        "user_input": [question],
        "response": [answer],
        "retrieved_contexts": [contexts],
    }
    dataset = Dataset.from_dict(data)

    metrics = [
        Faithfulness(llm=evaluator_llm),
        AnswerRelevancy(llm=evaluator_llm, embeddings=evaluator_embeddings),
    ]

    db: Session = SessionLocal()
    
    try:
        results = _run_ragas_evaluate_with_retry(dataset, metrics)
        
        try:
            faithfulness_val = results["faithfulness"]
        except (KeyError, TypeError, AttributeError):
            faithfulness_val = getattr(results, "faithfulness", None)

        try:
            relevance_val = results["answer_relevancy"]
        except (KeyError, TypeError, AttributeError):
            relevance_val = getattr(results, "answer_relevancy", None)

        faithfulness_score = _sanitize_score(faithfulness_val)
        relevance_score = _sanitize_score(relevance_val)

        log_entry = db.query(QueryLog).filter(QueryLog.id == log_id).first()
        if log_entry:
            log_entry.faithfulness_score = faithfulness_score
            log_entry.relevance_score = relevance_score
            db.commit()

    except Exception as e:
        print(f"Evaluation failed for Log {log_id} after retries: {e}")
        db.rollback()
        
        try:
            log_entry = db.query(QueryLog).filter(QueryLog.id == log_id).first()
            if log_entry:
                log_entry.faithfulness_score = 0.0
                log_entry.relevance_score = 0.0
                db.commit()
        except Exception:
            db.rollback()
            
    finally:
        db.close()