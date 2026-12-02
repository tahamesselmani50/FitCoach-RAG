import json

# Load FAISS before other native extensions on Windows.
from src.vector_store import build_index, load_index, save_index

import numpy as np
import pytest

from config import ROOT, Settings
from src.chunking import create_chunks
from src.embeddings import embed_query, generate_embeddings, load_model
from src.generator import GenerationError, generate_answer, validate_citations
from src.loader import extract_text, load_documents
from src.preprocessing import clean_text
from src.prompts import build_prompt
from src.retrieval import retrieve_chunks


@pytest.fixture(scope="module")
def corpus():
    return [{**d, "pages": extract_text(d)} for d in load_documents()]


def test_documents_and_pages(corpus):
    assert len(corpus) == 5
    assert sum(len(d["pages"]) for d in corpus) == 34
    for doc in corpus:
        assert [p["original_page_number"] for p in doc["pages"]] == doc["pages_used"]
        assert all(len(p["clean"]) > 200 for p in doc["pages"])


def test_missing_document(tmp_path):
    (tmp_path / "sources.json").write_text('[{"filename": "missing.pdf"}]', encoding="utf-8")
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path)


def test_cleaning_preserves_values():
    assert clean_text("1,2\u00a0g/kg\n  25 % \t pro\u00adtéines") == "1,2 g/kg 25 % protéines"


def test_chunk_metadata(corpus):
    chunks = create_chunks(corpus, 800, 150)
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)
    for c in chunks:
        assert c["character_count"] == len(c["text"]) <= 800
        assert c["source_url"].endswith(f'#page={c["original_page_number"]}')
        d = next(d for d in corpus if d["id"] == c["document_id"])
        assert c["original_page_number"] in d["pages_used"]


def test_faiss_persistence_and_dimension(tmp_path):
    vectors = np.array([[1, 0], [0, 1]], dtype="float32")
    index = build_index(vectors)
    save_index(tmp_path, index, [{"chunk_id": "1"}, {"chunk_id": "2"}], {"shape": [2, 2]})
    restored, chunks, _ = load_index(tmp_path)
    scores, ids = restored.search(vectors[:1], 2)
    assert list(ids[0]) == [0, 1] and scores[0, 0] == pytest.approx(1)
    assert restored.d == len(chunks) == 2


def test_embeddings_and_retrieval(corpus):
    model = load_model(Settings().embedding_model)
    excerpts = [
        {"text": "At least 2 days a week of muscle-strengthening activity.", "document_id": "activity"},
        {"text": "Sleep quality helps regulate attention and fatigue.", "document_id": "sleep"},
    ]
    matrix = generate_embeddings(excerpts, model)
    assert matrix.shape == (2, 384)
    assert np.linalg.norm(matrix, axis=1) == pytest.approx([1, 1], abs=1e-5)
    question = "Combien de jours de renforcement musculaire par semaine ?"
    assert embed_query(question, model).shape == (1, 384)
    results = retrieve_chunks(question, model, build_index(matrix), excerpts, 2)
    assert results[0]["document_id"] == "activity"
    assert results[0]["score"] >= results[1]["score"]


def test_prompt_and_citation_policy():
    sources = [{"citation": "S1", "document_name": "PDF", "original_page_number": 2, "text": "Extrait"}]
    messages = build_prompt("Question", sources)
    assert "[S1] PDF" in messages[1]["content"] and "Extrait" in messages[1]["content"]
    assert validate_citations(json.dumps({"status": "answer", "answer": "Réponse [S1]."}), sources)[1] == sources
    assert validate_citations(json.dumps({"status": "insufficient", "answer": "Corpus insuffisant."}), sources)[1:] == ([], True)
    for raw in ('{"status":"answer","answer":"Réponse [S9]"}',
                '{"status":"answer","answer":"Réponse [S1] [S9, p. 2]"}',
                '{"status":"answer","answer":"Réponse sans citation"}', "invalid"):
        with pytest.raises(GenerationError):
            validate_citations(raw, sources)


def test_missing_key_and_config():
    with pytest.raises(ValueError):
        Settings(chunk_overlap=800)
    with pytest.raises(GenerationError, match="GROQ_API_KEY"):
        generate_answer([], [], Settings())
    secret_marker = "private-unit-test-marker"
    assert secret_marker not in repr(Settings(api_key=secret_marker))
    assert (ROOT / ".env.example").read_text(encoding="utf-8").count("gsk_") == 1
    assert "/api key groq.txt" in (ROOT / ".gitignore").read_text(encoding="utf-8")


def test_api_error_has_sanitized_message(monkeypatch):
    import httpx
    from groq import AuthenticationError
    from src import generator

    class Rejected:
        def __init__(self, **options):
            self.chat = self
            self.completions = self

        def create(self, **options):
            req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
            raise AuthenticationError("private-test-marker", response=httpx.Response(401, request=req), body=None)

    monkeypatch.setattr(generator, "Groq", Rejected)
    with pytest.raises(GenerationError) as error:
        generate_answer([], [], Settings(api_key="private-test-marker"))
    assert str(error.value) == "Authentification Groq refusée."


def test_retrieval_keeps_a_close_alternate_document(monkeypatch):
    from src import retrieval

    query = np.array([[1, 0]], dtype="float32")
    monkeypatch.setattr(retrieval, "embed_query", lambda *args: query)
    matrix = np.array([[1, 0], [0.8, 0.6], [0.6, 0.8]], dtype="float32")
    chunks = [{"document_id": d} for d in ("a", "a", "b")]
    results = retrieval.retrieve_chunks("Question", None, build_index(matrix), chunks, 2)
    assert [p["document_id"] for p in results] == ["a", "b"]
    assert [p["score"] for p in results] == pytest.approx([1.0, 0.6])
