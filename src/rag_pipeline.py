from time import perf_counter

# Load FAISS before other native extensions on Windows.
from src.vector_store import build_index, load_index, save_index

from config import ROOT
from src.chunking import create_chunks
from src.embeddings import DEFAULT_MODEL, REVISION, generate_embeddings, load_model
from src.generator import generate_answer
from src.loader import extract_text, load_documents
from src.prompts import build_prompt
from src.retrieval import retrieve_chunks

STORAGE = ROOT / "storage"

def corpus_signature(documents, settings):
    return {"sources": [{k: d[k] for k in ("id", "sha256", "pages_used", "title", "download_url")}
                        for d in documents],
            "embedding_model": settings.embedding_model,
            "revision": REVISION if settings.embedding_model == DEFAULT_MODEL else None,
            "chunk_size": settings.chunk_size,
            "chunk_overlap": settings.chunk_overlap}

def prepare_corpus(settings):
    docs = load_documents()
    docs = [{**doc, "pages": extract_text(doc)} for doc in docs]
    signature = corpus_signature(docs, settings)
    try:
        index, chunks, stats = load_index(STORAGE)
        if stats["signature"] == signature:
            return docs, index, chunks, stats
    except (FileNotFoundError, ValueError, KeyError, RuntimeError):
        pass
    model = load_model(settings.embedding_model)
    chunks = create_chunks(docs, settings.chunk_size, settings.chunk_overlap)
    start = perf_counter()
    vectors = generate_embeddings(chunks, model)
    stats = {"signature": signature, "shape": list(vectors.shape),
             "embedding_s": perf_counter() - start}
    index = build_index(vectors)
    save_index(STORAGE, index, chunks, stats)
    return docs, index, chunks, stats

def diagnose(question, index, chunks, settings, top_k=None):
    question = question.strip()
    if not 1 <= len(question) <= 1000:
        raise ValueError("La question doit contenir entre 1 et 1 000 caractères.")
    model = load_model(settings.embedding_model)
    start = perf_counter()
    retrieved = retrieve_chunks(question, model, index, chunks, top_k or settings.top_k)
    return {"question": question, "retrieved": retrieved, "retrieval_s": perf_counter() - start,
            "messages": build_prompt(question, retrieved)}

def generate_from_diagnostic(diagnostic, settings):
    result = generate_answer(diagnostic["messages"], diagnostic["retrieved"], settings)
    return {**diagnostic, **result, "total_s": diagnostic["retrieval_s"] + result["generation_s"]}

def answer_question(question, index, chunks, settings):
    return generate_from_diagnostic(diagnose(question, index, chunks, settings), settings)
