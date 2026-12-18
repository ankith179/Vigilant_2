import os
from dataclasses import dataclass, field


@dataclass
class Settings:
    database_path: str = os.getenv("VIGILANT_DB", "vigilant.db")
    document_path: str = os.getenv("VIGILANT_DOC_DB",
                                   "vigilant-documents.json")
    ollama_url: str = os.getenv("OLLAMA_URL", "http://127.0.0.1:11434")
    llm_model: str = os.getenv("VIGILANT_LLM", "qwen3:8b")
    llm_gpu_model: str = os.getenv("VIGILANT_LLM_GPU", "qwen3:14b")
    llm_enabled: bool = os.getenv("VIGILANT_USE_LLM", "") == "1"
    llm_timeout: float = float(os.getenv("VIGILANT_LLM_TIMEOUT", "30"))
    context_tokens: int = int(os.getenv("VIGILANT_CONTEXT_TOKENS", "16384"))
    evidence_chars: int = int(os.getenv("VIGILANT_EVIDENCE_CHARS", "12000"))
    # Optional adapters (adapters.py); defaults keep local stores only.
    vector_backend: str = os.getenv("VIGILANT_VECTOR_DB", "memory")
    vector_path: str = os.getenv("VIGILANT_VECTOR_PATH", "")
    neo4j_uri: str = os.getenv("NEO4J_URI", "bolt://127.0.0.1:7687")
    neo4j_user: str = os.getenv("NEO4J_USER", "neo4j")
    neo4j_password: str = field(
        default_factory=lambda: os.getenv("NEO4J_PASSWORD", ""),
        repr=False)


settings = Settings()
