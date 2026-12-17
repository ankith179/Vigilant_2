import os
from dataclasses import dataclass


@dataclass
class Settings:
    database_path: str = os.getenv("VIGILANT_DB", "vigilant.db")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    llm_model: str = os.getenv("VIGILANT_LLM", "qwen3:8b")
    llm_gpu_model: str = os.getenv("VIGILANT_LLM_GPU", "qwen3:14b")
    llm_enabled: bool = os.getenv("VIGILANT_USE_LLM", "") == "1"
    llm_timeout: float = float(os.getenv("VIGILANT_LLM_TIMEOUT", "30"))
    context_tokens: int = int(os.getenv("VIGILANT_CONTEXT_TOKENS", "16384"))
    evidence_chars: int = int(os.getenv("VIGILANT_EVIDENCE_CHARS", "12000"))


settings = Settings()
