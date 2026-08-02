from sqlalchemy import Column, Integer, String, Text, DateTime, Float
from datetime import datetime
from app.db.postgres import Base

class QueryLog(Base):
    __tablename__ = "query_logs"

    id = Column(Integer, primary_key=True, index=True)
    user_query = Column(Text, nullable=False)
    llm_answer = Column(Text, nullable=False)
    department = Column(String, nullable=True)
    
    # Columns for the Evaluation Framework
    faithfulness_score = Column(Float, nullable=True)
    relevance_score = Column(Float, nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow)