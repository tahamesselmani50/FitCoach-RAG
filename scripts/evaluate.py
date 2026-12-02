import argparse
import csv
import json
from datetime import datetime, timezone

from config import ROOT, get_settings
from src.generator import GenerationError
from src.rag_pipeline import answer_question, prepare_corpus

FOLDER = ROOT / "evaluation"
FIELDS = ("id", "type", "question", "expected", "expected_pages", "answer", "sources",
          "relevance", "sources_correct", "analysis", "total_s", "usage", "model", "error")

def export(rows):
    (FOLDER / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    with (FOLDER / "results.csv").open("w", newline="", encoding="utf-8-sig") as f:
        csv_writer = csv.DictWriter(f, fieldnames=FIELDS)
        csv_writer.writeheader()
        for row in rows:
            values = {field: row.get(field, "") for field in FIELDS}
            values["sources"] = " ; ".join(
                f'{p["citation"]} {p["document_name"]}, p. {p["original_page_number"]}'
                for p in row.get("sources", [])
            )
            csv_writer.writerow(values)

def evaluate(selected):
    settings = get_settings()
    _, index, chunks, _ = prepare_corpus(settings)
    cases = json.loads((FOLDER / "test_cases.json").read_text(encoding="utf-8"))
    path = FOLDER / "results.json"
    rows = {r["id"]: r for r in json.loads(path.read_text(encoding="utf-8"))} if path.exists() else {}
    for case in cases:
        if selected and case["id"] not in selected:
            continue
        row = {**case, "executed_utc": datetime.now(timezone.utc).isoformat(),
               "relevance": "À vérifier", "sources_correct": "À vérifier",
               "analysis": "Relecture des passages et citations requise."}
        try:
            row.update(answer_question(case["question"], index, chunks, settings))
        except GenerationError as exc:
            row["error"] = str(exc)
        rows[case["id"]] = row
        export([rows[k] for k in sorted(rows)])
        print(case["id"], row.get("error") or f'{row["total_s"]:.2f} s', flush=True)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", action="append", choices=["T1", "T2", "T3", "T4", "T5"])
    evaluate(parser.parse_args().case)
