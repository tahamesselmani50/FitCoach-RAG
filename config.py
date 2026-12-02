import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

@dataclass(frozen=True)
class Settings:
    provider: str = "groq"
    model: str = "openai/gpt-oss-20b"
    api_key: str = field(default="", repr=False)
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    chunk_size: int = 800
    chunk_overlap: int = 150
    top_k: int = 5

    def __post_init__(self):
        if self.provider != "groq":
            raise ValueError("Le fournisseur configuré doit être Groq.")
        if not 0 <= self.chunk_overlap < self.chunk_size or not 1 <= self.top_k <= 12:
            raise ValueError("Paramètres de découpage ou Top-k invalides.")

def get_settings():
    defaults = Settings()
    return Settings(
        provider=os.getenv("LLM_PROVIDER") or defaults.provider,
        model=os.getenv("LLM_MODEL") or defaults.model,
        api_key=os.getenv("GROQ_API_KEY", ""),
        embedding_model=os.getenv("EMBEDDING_MODEL") or defaults.embedding_model,
        chunk_size=int(os.getenv("CHUNK_SIZE", defaults.chunk_size)),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", defaults.chunk_overlap)),
        top_k=int(os.getenv("TOP_K", defaults.top_k)),
    )
