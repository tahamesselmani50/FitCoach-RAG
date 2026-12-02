import json
from hashlib import sha256
from tempfile import NamedTemporaryFile
from pathlib import Path

import pymupdf
import requests

from config import ROOT

def download_corpus():
    data = ROOT / "data"
    records = json.loads((data / "sources.json").read_text(encoding="utf-8"))
    folder = data / "documents"
    folder.mkdir(exist_ok=True)
    for record in records:
        path = folder / record["filename"]
        expected = record["sha256"]
        if path.exists() and sha256(path.read_bytes()).hexdigest() == expected:
            print(f"{path.name} : déjà vérifié")
            continue
        response = requests.get(record["download_url"], timeout=(10, 45))
        response.raise_for_status()
        content = response.content
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Version différente de celle évaluée : {path.name}")
        with pymupdf.open(stream=content) as pdf:
            if not pdf.is_pdf or len(pdf) != record["page_count"]:
                raise ValueError(f"PDF incorrect : {path.name}")
        with NamedTemporaryFile(dir=folder, delete=False) as tmp:
            tmp.write(content)
        Path(tmp.name).replace(path)
        print(f"{path.name} : {len(record['pages_used'])} pages sélectionnées")

if __name__ == "__main__":
    download_corpus()
