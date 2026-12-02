import os
from functools import lru_cache
from threading import Lock

from config import ROOT

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
REVISION = "e8f8c211226b894fcb81acc59f3b34ba3efd5f42"

_MODEL_LOCK = Lock()

def load_model(name):
    with _MODEL_LOCK:
        return _load_model(name)

@lru_cache(maxsize=1)
def _load_model(name):
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    import torch
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    from sentence_transformers import SentenceTransformer
    local = ROOT / ".cache" / "minilm"
    if name == DEFAULT_MODEL and (local / "model.safetensors").is_file():
        return SentenceTransformer(str(local), device="cpu", trust_remote_code=False, local_files_only=True)
    revision = REVISION if name == DEFAULT_MODEL else None
    return SentenceTransformer(name, revision=revision, device="cpu", trust_remote_code=False)

def generate_embeddings(chunks, model):
    return model.encode([chunk["text"] for chunk in chunks], batch_size=32,
                        normalize_embeddings=True, convert_to_numpy=True).astype("float32")

def embed_query(question, model):
    return model.encode([question], normalize_embeddings=True,
                        convert_to_numpy=True).astype("float32")
