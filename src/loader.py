import json
from hashlib import sha256
from pathlib import Path

import pymupdf

from config import ROOT
from src.preprocessing import clean_text

def load_documents(data_dir=ROOT / "data"):
    records = json.loads((data_dir / "sources.json").read_text(encoding="utf-8"))
    documents = []
    for record in records:
        path = data_dir / "documents" / Path(record["filename"]).name
        if not path.is_file():
            raise FileNotFoundError(f"PDF manquant : {path.name}. Lancez le téléchargement du corpus.")
        if path.suffix.lower() != ".pdf":
            raise ValueError(f"Format non pris en charge : {path.name}")
        checksum = sha256(path.read_bytes()).hexdigest()
        if record.get("sha256") and record["sha256"] != checksum:
            raise ValueError(f"Version du PDF différente du manifeste : {path.name}")
        with pymupdf.open(path) as pdf:
            if not pdf.is_pdf or pdf.needs_pass or len(pdf) != record["page_count"]:
                raise ValueError(f"PDF invalide ou version inattendue : {path.name}")
        documents.append({**record, "path": path, "bytes": path.stat().st_size,
                          "sha256": checksum, "status": "Chargé"})
    return documents

def extract_text(document):
    pages = []
    with pymupdf.open(document["path"]) as pdf:
        for number in document["pages_used"]:
            if not 1 <= number <= len(pdf):
                raise ValueError(f"Page inexistante : {number}")
            page = pdf[number - 1]
            raw = page.get_text()
            # Les blocs préservent les paragraphes d'une colonne. PyMuPDF réunit les mots césurés.
            blocks = page.get_text("blocks", flags=pymupdf.TEXTFLAGS_BLOCKS |
                                   pymupdf.TEXT_DEHYPHENATE)
            clean = "\n\n".join(filter(None, (clean_text(b[4]) for b in blocks if b[6] == 0)))
            pages.append({"page_number": number, "original_page_number": number,
                          "raw": raw, "clean": clean})
    return pages
