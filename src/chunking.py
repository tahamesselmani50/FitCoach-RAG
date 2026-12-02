from langchain_text_splitters import RecursiveCharacterTextSplitter

def create_chunks(documents, chunk_size, chunk_overlap):
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = []
    for document in documents:
        for page in document["pages"]:
            page_num = page["original_page_number"]
            for i, segment in enumerate(dict.fromkeys(splitter.split_text(page["clean"])), 1):
                chunks.append({
                    "chunk_id": f'{document["id"]}-p{page_num}-{i}',
                    "document_id": document["id"], "document_name": document["title"],
                    "source_url": f'{document["download_url"]}#page={page_num}',
                    "page_number": page["page_number"], "original_page_number": page_num,
                    "text": segment, "character_count": len(segment),
                })
    if not chunks:
        raise ValueError("Aucun passage extractible dans le corpus.")
    return chunks
