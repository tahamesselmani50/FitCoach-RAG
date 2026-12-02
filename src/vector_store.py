import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import faiss

def build_index(vectors):
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)
    return index

def save_index(directory, index, chunks, stats):
    directory.mkdir(parents=True, exist_ok=True)
    encoded = faiss.serialize_index(index).tobytes()
    payload = {"chunks": chunks, "stats": stats, "sha256": sha256(encoded).hexdigest()}
    for target, content in [("index.faiss", encoded),
                            ("index.json", json.dumps(payload, ensure_ascii=False).encode("utf-8"))]:
        with NamedTemporaryFile(dir=directory, delete=False) as tmp:
            tmp.write(content)
        Path(tmp.name).replace(directory / target)

def load_index(directory):
    payload = json.loads((directory / "index.json").read_text(encoding="utf-8"))
    path = directory / "index.faiss"
    if sha256(path.read_bytes()).hexdigest() != payload["sha256"]:
        raise ValueError("Index incomplet. Reconstruisez-le.")
    index = faiss.read_index(str(path))
    chunks, stats = payload["chunks"], payload["stats"]
    if (not isinstance(index, faiss.IndexFlatIP) or index.ntotal != len(chunks)
            or [index.ntotal, index.d] != stats["shape"]):
        raise ValueError("L’index, les métadonnées et les mesures ne concordent pas.")
    return index, chunks, stats
