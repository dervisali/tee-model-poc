"""Checkpointed extraction and embedding of files materialized from approved Drive.

No Drive credentials or bearer URLs are stored here. The input inventory and
download checksums are supplied by the connected Drive import workflow.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import sqlite3
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
SUPPORTED = {".pdf", ".docx", ".pptx", ".txt", ".md", ".jpg", ".jpeg", ".png", ".xlsx", ".doc"}


def atomic_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def extract_one(record: dict, target: str) -> dict:
    os.environ["OMP_THREAD_LIMIT"] = "1"
    path = Path(record["path"])
    pages, empty_pages, ocr_pages, errors, pending_ocr = [], [], [], [], []
    try:
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != record["sha256"]:
            raise ValueError("Downloaded checksum changed before extraction")
        if path.suffix.lower() == ".pdf":
            import pypdfium2 as pdfium
            with pdfium.PdfDocument(str(path)) as pdf:
                for number, page in enumerate(pdf, start=1):
                    textpage = page.get_textpage()
                    try:
                        text = textpage.get_text_range()
                    finally:
                        textpage.close()
                    if len(text.strip()) < 25:
                        pending_ocr.append(number)
                    text = " ".join(text.replace("\x00", " ").split())
                    if text:
                        pages.append({"page": number, "text": text})
                    else:
                        empty_pages.append(number)
                    page.close()
                total_pages = len(pdf)
        elif path.suffix.lower() == ".xlsx":
            import openpyxl
            workbook = openpyxl.load_workbook(path, read_only=True, data_only=True)
            try:
                for sheet in workbook:
                    lines = []
                    for row_number, row in enumerate(sheet.iter_rows(values_only=True), 1):
                        values = [f"{openpyxl.utils.get_column_letter(col)}={value}" for col, value in enumerate(row, 1) if value is not None]
                        if values:
                            lines.append(f"Feuille {sheet.title}, ligne {row_number}: " + "; ".join(values))
                    for offset in range(0, len(lines), 15):
                        pages.append({"page": len(pages) + 1, "text": "\n".join(lines[offset:offset + 15])})
            finally:
                workbook.close()
            total_pages = 0  # Worksheet rows are not physical pages.
        elif path.suffix.lower() == ".doc":
            import subprocess
            text = subprocess.run(["textutil", "-convert", "txt", "-stdout", str(path)],
                                  check=True, capture_output=True, text=True, timeout=90).stdout
            pages = [{"page": 1, "text": text}] if text.strip() else []
            total_pages = 0  # Plain-text conversion does not preserve pagination.
        else:
            from src.document_loaders import load_document

            loaded = load_document(path)
            total_pages = len(loaded)
            pages = [{"page": p.page or n, "text": p.text} for n, p in enumerate(loaded, 1) if p.text.strip()]
        result = {"sha256": record["sha256"], "pages": pages, "page_count": total_pages,
                  "empty_pages": empty_pages, "ocr_pages": ocr_pages, "page_errors": errors,
                  "pending_ocr": pending_ocr,
                  "error": None if pages or pending_ocr else "No extractable text after OCR"}
    except Exception as exc:
        result = {"sha256": record["sha256"], "pages": [], "error": f"{type(exc).__name__}: {exc}"}
    atomic_json(Path(target), result)
    return {"sha256": record["sha256"], "pages": len(result["pages"]), "error": result["error"]}


def download_records(db: Path) -> list[dict]:
    if not db.exists():
        return []
    with sqlite3.connect(db) as connection:
        connection.row_factory = sqlite3.Row
        return [dict(r) for r in connection.execute("SELECT * FROM downloads WHERE error IS NULL")]


def extract_loop(args) -> None:
    cache = args.work_dir / "extracted"
    cache.mkdir(parents=True, exist_ok=True)
    scheduled, futures, completed = set(), {}, 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, max_tasks_per_child=8) as pool:
        while True:
            records = download_records(args.downloads_db)
            pending = list({r["sha256"]: r for r in records if r["sha256"] not in scheduled and not (cache / (r["sha256"] + ".json")).exists()}.values())
            for record in pending[: max(0, args.workers * 2 - len(futures))]:
                scheduled.add(record["sha256"])
                future = pool.submit(extract_one, record, str(cache / (record["sha256"] + ".json")))
                futures[future] = record["sha256"]
            done = [f for f in futures if f.done()]
            for future in done:
                sha = futures.pop(future)
                try:
                    result = future.result()
                except Exception as exc:
                    result = {"sha256": sha, "pages": [], "error": type(exc).__name__}
                    atomic_json(cache / (sha + ".json"), result)
                completed += 1
                print(json.dumps({"extracted": completed, **result}), flush=True)
            atomic_json(args.work_dir / "extraction-status.json", {
                "downloaded_files": len(records), "unique_downloads": len({r["sha256"] for r in records}),
                "cached_extractions": len(list(cache.glob("*.json"))), "active": len(futures),
            })
            if (args.work_dir / "downloads.complete").exists() and not pending and not futures:
                return
            if not args.follow and not pending and not futures:
                return
            time.sleep(2)


def chunks(pages: list[dict], maximum: int = 2400):
    for page in pages:
        text = page["text"]
        start, number = 0, 0
        while start < len(text):
            end = min(start + maximum, len(text))
            if end < len(text):
                boundary = text.rfind(" ", start + maximum // 2, end)
                if boundary > start:
                    end = boundary
            yield page["page"], number, text[start:end].strip()
            start, number = end, number + 1


def ocr_one(item):
    os.environ["OMP_THREAD_LIMIT"] = "1"
    path, number, destination = item
    import pypdfium2 as pdfium
    import pytesseract
    try:
        with pdfium.PdfDocument(path) as pdf:
            page = pdf[number - 1]
            bitmap = page.render(scale=300 / 72)
            image = bitmap.to_pil()
            text = pytesseract.image_to_string(image, lang="fra+eng", timeout=90)
            image.close()
            bitmap.close()
            page.close()
        result = {"page": number, "text": " ".join(text.split()), "error": None}
    except Exception as exc:
        result = {"page": number, "text": "", "error": type(exc).__name__}
    atomic_json(Path(destination), result)
    return number


def ocr_loop(args):
    cache = args.work_dir / "extracted"
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool:
        while True:
            records = {r["sha256"]: r for r in download_records(args.downloads_db)}
            pending = []
            for path in sorted(cache.glob("*.json")):
                parsed = json.loads(path.read_text())
                if parsed.get("pending_ocr"):
                    pending.append((path, parsed))
            # Schedule across documents so a single scanned cover does not leave
            # the other workers idle. Page files remain the resume checkpoints.
            jobs, remaining, documents = {}, {}, {}
            for path, parsed in pending:
                record = records[parsed["sha256"]]
                page_cache = args.work_dir / "ocr-pages" / parsed["sha256"]
                page_cache.mkdir(parents=True, exist_ok=True)
                documents[path] = (parsed, page_cache)
                missing = [n for n in parsed["pending_ocr"] if not (page_cache / f"{n}.json").exists()]
                remaining[path] = len(missing)
                for number in missing:
                    future = pool.submit(ocr_one, (record["path"], number, str(page_cache / f"{number}.json")))
                    jobs[future] = path

            def finish(path):
                parsed, page_cache = documents.pop(path)
                pages = {p["page"]: p["text"] for p in parsed["pages"]}
                for number in parsed["pending_ocr"]:
                    result = json.loads((page_cache / f"{number}.json").read_text())
                    if result["text"]:
                        pages[number] = result["text"]
                    if result["error"]:
                        parsed["page_errors"].append({"page": number, "error": result["error"]})
                parsed["ocr_pages"] = sorted(set(parsed.get("ocr_pages", []) + parsed["pending_ocr"]))
                parsed["pending_ocr"] = []
                parsed["pages"] = [{"page": n, "text": text} for n, text in sorted(pages.items()) if text.strip()]
                parsed["empty_pages"] = [n for n in range(1, parsed["page_count"] + 1) if n not in pages]
                parsed["error"] = None if parsed["pages"] else "No extractable text after OCR"
                atomic_json(path, parsed)
                print(json.dumps({"ocr_completed": parsed["sha256"], "pages": len(parsed["pages"]),
                                  "page_errors": len(parsed["page_errors"])}), flush=True)

            for path, count in remaining.items():
                if count == 0:
                    finish(path)
            for future in concurrent.futures.as_completed(jobs):
                future.result()
                path = jobs[future]
                remaining[path] -= 1
                if remaining[path] == 0:
                    finish(path)
            atomic_json(args.work_dir / "ocr-status.json", {"pending_files": len(pending)})
            if (args.work_dir / "native-extraction.complete").exists() and not pending:
                (args.work_dir / "extraction.complete").touch()
                return
            time.sleep(3)


def embed_loop(args) -> None:
    import chromadb
    from src.embeddings import embed_passages
    from src.config import settings

    inventory = json.loads(args.inventory.read_text())
    file_by_id = {f["id"]: f for f in inventory["files"] if Path(f["name"]).suffix.lower() in SUPPORTED and not f["name"].startswith("~$")}
    target = args.work_dir / "corpus"
    target.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(target / "chroma"))
    collection = client.get_or_create_collection("custom_children", metadata={
        "hnsw:space": "cosine", "source_folder_id": inventory["source_folder_id"],
        "embedding_model": settings.EMBEDDING_MODEL, "embedding_dimension": settings.EMBEDDING_DIMENSION,
    })
    ledger_path = args.work_dir / "embedded.json"
    ledger = json.loads(ledger_path.read_text()) if ledger_path.exists() else {}
    batch_progress_path = args.work_dir / "embedding-batches.json"
    batch_progress = json.loads(batch_progress_path.read_text()) if batch_progress_path.exists() else {}
    cache = args.work_dir / "extracted"
    while True:
        records = download_records(args.downloads_db)
        canonical = {}
        for r in records:
            if r["id"] in file_by_id:
                canonical.setdefault(r["sha256"], r)
        progress = False
        for sha, record in canonical.items():
            if sha in ledger or not (cache / (sha + ".json")).exists():
                continue
            parsed = json.loads((cache / (sha + ".json")).read_text())
            if parsed.get("pending_ocr"):
                continue
            file = file_by_id[record["id"]]
            if parsed.get("error"):
                ledger[sha] = {"drive_file_id": file["id"], "error": parsed["error"], "vector_count": 0}
                atomic_json(ledger_path, ledger)
                continue
            parts = list(chunks(parsed["pages"]))
            def embed_batch(item):
                offset, batch = item
                vectors = embed_passages([part[2] for part in batch], batch_size=24)
                time.sleep(0.15)
                return offset, batch, vectors

            remaining = [(offset, parts[offset:offset + 24]) for offset in range(batch_progress.get(sha, 0), len(parts), 24)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
                for offset, batch, embeddings in pool.map(embed_batch, remaining):
                    collection.upsert(
                        ids=[f"{sha[:24]}_p{page}_c{part}" for page, part, _ in batch],
                        embeddings=embeddings, documents=[part[2] for part in batch],
                        metadatas=[{"parent_id": f"{sha[:24]}_p{page}_c{part}", "filename": file["name"],
                                    "page": page if Path(file["name"]).suffix.lower() not in {".xlsx", ".doc"} else -1, "source": "approved_drive", "drive_file_id": file["id"],
                                    "drive_path": file["path"], "source_folder_id": inventory["source_folder_id"]}
                                   for page, part, _ in batch],
                    )
                    batch_progress[sha] = offset + len(batch)
                    atomic_json(batch_progress_path, batch_progress)
            ledger[sha] = {"drive_file_id": file["id"], "vector_count": len(parts),
                           "page_count": parsed["page_count"],
                           "char_count": sum(len(p["text"]) for p in parsed["pages"]),
                           "empty_pages": parsed["empty_pages"], "page_errors": parsed["page_errors"], "error": None}
            atomic_json(ledger_path, ledger)
            batch_progress.pop(sha, None)
            atomic_json(batch_progress_path, batch_progress)
            progress = True
            print(json.dumps({"embedded_unique_files": len(ledger), "vectors": collection.count(),
                              "file": file["name"]}), flush=True)
        atomic_json(args.work_dir / "embedding-status.json", {"processed_unique_files": len(ledger),
                    "vectors": collection.count(), "errors": sum(bool(v.get("error")) for v in ledger.values())})
        if (args.work_dir / "extraction.complete").exists() and all(sha in ledger for sha in canonical):
            break
        if not args.follow and not progress:
            break
        time.sleep(3)
    records_by_id = {r["id"]: r for r in records}
    documents, skipped = [], []
    for file in inventory["files"]:
        record = records_by_id.get(file["id"])
        if Path(file["name"]).suffix.lower() not in SUPPORTED or file["name"].startswith("~$"):
            skipped.append({"filename": file["path"], "reason": "Unsupported format", "drive_file_id": file["id"]})
            continue
        result = ledger.get(record["sha256"], {}) if record else {}
        if not record or result.get("error") or not result.get("vector_count"):
            skipped.append({"filename": file["path"], "reason": result.get("error") or "Download or extraction incomplete", "drive_file_id": file["id"]})
            continue
        documents.append({"document_id": file["id"], "filename": file["name"], "drive_path": file["path"],
                          "drive_file_id": file["id"], "drive_url": file["url"], "sha256": record["sha256"],
                          "canonical_drive_file_id": result["drive_file_id"], "page_count": result["page_count"],
                          "char_count": result["char_count"], "empty_pages": result["empty_pages"],
                          "page_errors": result["page_errors"]})
    index = {"workspace_id": "approved_drive", "source_folder_id": inventory["source_folder_id"],
             "source_url": inventory["source_url"], "topic": {"label": "Terminologie militaire et français de spécialité",
             "status": "approved_drive_import", "keywords": ["militaire", "français", "terminologie"]},
             "documents": documents, "skipped": skipped, "parents": [], "parent_count": collection.count(),
             "document_profiles": [], "document_relationships": [], "created_at": int(time.time()),
             "vector_index": {"backend": "chroma", "collection": "custom_children", "path": str(target / "chroma"),
                              "embedding_model": settings.EMBEDDING_MODEL, "embedding_dimension": settings.EMBEDDING_DIMENSION,
                              "vector_count": collection.count()}}
    atomic_json(target / "index.json", index)
    print(json.dumps({"finished": True, "documents": len(documents), "skipped": len(skipped), "vectors": collection.count()}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["extract", "ocr", "embed"])
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--downloads-db", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    {"extract": extract_loop, "ocr": ocr_loop, "embed": embed_loop}[args.action](args)


if __name__ == "__main__":
    main()
