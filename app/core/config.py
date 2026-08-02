from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    PROJECT_NAME: str = "Enterprise Knowledge Hub API"
    VERSION: str = "1.0.0"
    
    # API Keys
    OPENAI_API_KEY: str | None = None
    
    # Qdrant Config
    QDRANT_URL: str = "http://localhost:6333"

    class Config:
        env_file = ".env"
        extra = "ignore"

# Instantiate settings to be used across the app
settings = Settings()