from src.embeddings import embed_query

def retrieve_chunks(question, model, index, chunks, top_k):
    query = embed_query(question, model)
    scores, indexes = index.search(query, min(2 * top_k, len(chunks)))
    ranked = [(float(score), chunks[i]) for i, score in zip(indexes[0], scores[0]) if i >= 0]
    selected = ranked[:top_k]
    if len(selected) > 1:
        first_document = selected[0][1]["document_id"]
        if all(chunk["document_id"] == first_document for _, chunk in selected):
            alternate = next((hit for hit in ranked[top_k:]
                              if hit[1]["document_id"] != first_document), None)
            if alternate is not None:
                selected[-1] = alternate
    return [{**chunk, "score": score, "citation": f"S{rank}"}
            for rank, (score, chunk) in enumerate(selected, 1)]
