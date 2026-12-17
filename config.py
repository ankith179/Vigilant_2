import os
from dataclasses import dataclass


@dataclass
class Settings:
    database_path: str = os.getenv("VIGILANT_DB", "vigilant.db")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    llm_model: str = os.getenv("VIGILANT_LLM", "qwen3:8b")
    context_tokens: int = int(os.getenv("VIGILANT_CONTEXT_TOKENS", "16384"))


settings = Settings()
