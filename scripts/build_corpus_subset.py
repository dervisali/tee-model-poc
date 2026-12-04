"""Build a smaller approved-corpus snapshot from a full import, without re-embedding.

Reads the full corpus (index.json + chroma/) READ-ONLY semantics: callers should pass a
clone, because opening a Chroma store can mutate chroma.sqlite3. Selects whole documents:
  * every document in the non-archive "core" folders is kept,
  * the archive is sampled per family (evenly spaced documents) up to a vector cap, so
    hundreds of issues of one magazine cannot dominate retrieval,
  * any filename listed in --always-keep-id is kept (e.g. the previously published set).
Writes <out>/index.json + <out>/chroma and a manifest describing what was kept/excluded.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path

CORE_FOLDERS = {"EreWerra_PDFler", "Terre Mag", "Askerî Fransızca Eğitimi"}
ARCHIVE = "Askerî Arşiv"
DEFAULT_CAP = 1500
FAMILY_CAPS = {"armees": 2500, "air_actualites": 2500, "archive_root_other": 2000}


def family(drive_path: str) -> str:
    parts = drive_path.split("/")
    if parts[0] != ARCHIVE:
        return "core:" + parts[0]
    if len(parts) > 2:  # archive sub-folder (Cols Bleus, Marine Nationale, ...)
        name = re.sub(r"[ _]+", "_", parts[1].lower())
        return "air_actualites" if name.startswith("air_actualit") else name
    name = parts[-1].lower()
    if "air_actualit" in name or "air actualit" in name:
        return "air_actualites"
    if "armees" in name or "armées" in name:
        return "armees"
    if "cols_bleus" in name or "cols bleus" in name:
        return "cols_bleus"
    return "archive_root_other"


def select(per_doc: dict[str, int], paths: dict[str, str], always_keep: set[str], scale: float):
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for fid in sorted(per_doc, key=lambda f: paths[f]):
        groups[family(paths[fid])].append(fid)
    keep: set[str] = set(always_keep & set(per_doc))
    report = {}
    for fam, fids in groups.items():
        if fam.startswith("core:"):
            chosen = list(fids)
        else:
            cap = int(FAMILY_CAPS.get(fam, DEFAULT_CAP) * scale)
            chosen, used = [], sum(per_doc[f] for f in fids if f in keep)
            stride = max(1, len(fids) // max(1, cap // 60))
            for fid in fids[::stride] + fids:  # evenly spaced first, then fill in order
                if used >= cap:
                    break
                if fid in keep or fid in chosen:
                    continue
                chosen.append(fid)
                used += per_doc[fid]
        keep.update(chosen)
        report[fam] = {
            "documents_total": len(fids), "documents_kept": sum(f in keep for f in fids),
            "vectors_total": sum(per_doc[f] for f in fids),
            "vectors_kept": sum(per_doc[f] for f in fids if f in keep),
        }
    return keep, report


def main() -> None:
    import chromadb

    ap = argparse.ArgumentParser()
    ap.add_argument("--source", type=Path, required=True, help="clone of the full corpus dir")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--always-keep-id", action="append", default=[], help="drive_file_id to always keep")
    ap.add_argument("--scale", type=float, default=1.0, help="multiplier for archive family caps")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    index = json.loads((args.source / "index.json").read_text(encoding="utf-8"))
    src = chromadb.PersistentClient(path=str(args.source / "chroma")).get_collection("custom_children")
    per_doc: collections.Counter = collections.Counter()
    paths: dict[str, str] = {}
    for off in range(0, src.count(), 2000):
        for m in src.get(limit=2000, offset=off, include=["metadatas"])["metadatas"]:
            per_doc[m["drive_file_id"]] += 1
            paths[m["drive_file_id"]] = m["drive_path"]
    keep, report = select(dict(per_doc), paths, set(args.always_keep_id), args.scale)
    total = sum(per_doc[f] for f in keep)
    print(json.dumps({"documents": len(keep), "vectors": total, "families": report}, ensure_ascii=False, indent=1))
    if args.dry_run:
        return

    args.out.mkdir(parents=True, exist_ok=True)
    dst = chromadb.PersistentClient(path=str(args.out / "chroma")).get_or_create_collection(
        "custom_children", metadata=dict(src.metadata or {}))
    for off in range(0, src.count(), 1000):
        page = src.get(limit=1000, offset=off, include=["embeddings", "documents", "metadatas"])
        rows = [i for i, m in enumerate(page["metadatas"]) if m["drive_file_id"] in keep]
        if rows:
            dst.upsert(ids=[page["ids"][i] for i in rows],
                       embeddings=[page["embeddings"][i] for i in rows],
                       documents=[page["documents"][i] for i in rows],
                       metadatas=[page["metadatas"][i] for i in rows])
    count = dst.count()
    assert count == total, (count, total)
    docs = [d for d in index["documents"] if d.get("drive_file_id") in keep or d.get("canonical_drive_file_id") in keep]
    index["documents"] = docs
    index["parent_count"] = count
    index["vector_index"]["vector_count"] = count
    index["vector_index"]["path"] = str(args.out / "chroma")
    (args.out / "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    (args.out / "subset-manifest.json").write_text(
        json.dumps({"vectors": count, "documents": len(docs), "families": report}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print(json.dumps({"built": True, "documents": len(docs), "vectors": count}))


if __name__ == "__main__":
    main()
