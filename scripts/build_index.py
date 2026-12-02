from config import get_settings
from src.rag_pipeline import prepare_corpus

if __name__ == "__main__":
    docs, index, chunks, stats = prepare_corpus(get_settings())
    print(f"{len(docs)} PDF, {sum(len(d['pages']) for d in docs)} pages utilisées, "
          f"{len(chunks)} chunks, {type(index).__name__}, matrice {stats['shape']}, "
          f"embeddings en {stats['embedding_s']:.2f} s.")
