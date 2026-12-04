"""Restore and validate the immutable corpus from the owner's approved Drive folder.

The source allowlist is an offline import manifest, never a model-generated claim.
This module does not ingest the legacy DELF corpus or change citation policies.
"""
from __future__ import annotations

import hashlib
import json
import logging
import shutil
import tarfile
import tempfile
from functools import lru_cache
from pathlib import Path

from src.config import settings

WORKSPACE_ID = "approved_drive"


def workspace() -> Path:
    return settings.CUSTOM_CORPUS_ROOT / WORKSPACE_ID


@lru_cache(maxsize=2)
def _read_index(path: str) -> dict:
    index = json.loads(Path(path).read_text(encoding="utf-8"))
    if index.get("source_folder_id") != settings.APPROVED_DRIVE_FOLDER_ID:
        raise RuntimeError("The corpus is not from the approved Drive folder.")
    vectors = index.get("vector_index", {})
    if vectors.get("embedding_model") != settings.EMBEDDING_MODEL:
        raise RuntimeError("Approved corpus embedding model differs from runtime.")
    if vectors.get("embedding_dimension") != settings.EMBEDDING_DIMENSION:
        raise RuntimeError("Approved corpus embedding dimension differs from runtime.")
    if not index.get("documents") or not vectors.get("vector_count"):
        raise RuntimeError("The approved Drive corpus is empty.")
    # Snapshot locations are portable; the importer cannot dictate runtime paths.
    vectors["path"] = str(Path(path).parent / "chroma")
    return index


def load_index() -> dict:
    return _read_index(str(workspace() / "index.json"))


def extract_snapshot(archive: Path, destination: Path, sha256: str) -> None:
    digest = hashlib.sha256()
    with archive.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != sha256:
        raise RuntimeError("Approved corpus snapshot checksum mismatch.")
    with tarfile.open(archive, "r:gz") as tar:
        for member in tar.getmembers():
            name = Path(member.name)
            if name.is_absolute() or ".." in name.parts or not (member.isfile() or member.isdir()):
                raise RuntimeError("Invalid approved corpus archive member.")
        tar.extractall(destination, filter="data")


def restore() -> None:
    if not settings.ENABLE_APPROVED_DRIVE_CORPUS:
        return
    if not all((settings.APPROVED_CORPUS_BUCKET, settings.APPROVED_CORPUS_OBJECT,
                settings.APPROVED_CORPUS_SHA256)):
        raise RuntimeError("Approved corpus snapshot configuration is incomplete.")
    from google.cloud import storage

    root = settings.CUSTOM_CORPUS_ROOT
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="approved-restore-", dir=root) as temporary:
        staging = Path(temporary)
        archive = staging / "corpus.tar.gz"
        storage.Client(project=settings.GOOGLE_CLOUD_PROJECT).bucket(
            settings.APPROVED_CORPUS_BUCKET
        ).blob(settings.APPROVED_CORPUS_OBJECT).download_to_filename(str(archive), timeout=600)
        extract_snapshot(archive, staging / "contents", settings.APPROVED_CORPUS_SHA256)
        imported = staging / "contents"
        _read_index.cache_clear()
        index = _read_index(str(imported / "index.json"))
        target = workspace()
        if target.exists():
            shutil.rmtree(target)
        imported.rename(target)
        _read_index.cache_clear()
    index = load_index()
    import chromadb

    collection = chromadb.PersistentClient(path=str(workspace() / "chroma")).get_collection("custom_children")
    if collection.count() != index["vector_index"]["vector_count"]:
        raise RuntimeError("Approved corpus vector count mismatch.")
    if (collection.metadata or {}).get("source_folder_id") != settings.APPROVED_DRIVE_FOLDER_ID:
        raise RuntimeError("Vector index has a different source provenance.")
    logging.info("Approved Drive corpus ready: folder=%s files=%d vectors=%d",
                 settings.APPROVED_DRIVE_FOLDER_ID, len(index["documents"]),
                 index["vector_index"]["vector_count"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    restore()
