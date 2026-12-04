"""Approved-folder policy must fail closed on every legacy corpus fallback."""
import hashlib
import io
import tarfile

import pytest
from fastapi.testclient import TestClient

from src import approved_corpus, custom_corpus
from web import main


@pytest.fixture
def restricted(monkeypatch):
    monkeypatch.setattr(main.settings, "ENABLE_APPROVED_DRIVE_CORPUS", True)
    monkeypatch.setattr(main, "_custom_corpus_state_for_request", lambda request: {"status": "idle"})
    monkeypatch.setattr(main, "_custom_corpus_summary_for_request", lambda request: None)
    def forbidden(*args, **kwargs):
        pytest.fail("A request reached an unapproved legacy corpus path")
    monkeypatch.setattr(main, "chat_stream", forbidden)
    monkeypatch.setattr(main, "_get_or_generate_simulation", forbidden)
    monkeypatch.setattr(custom_corpus, "start_custom_index_job", forbidden)
    return TestClient(main.app)


def test_upload_overrides_default_only_for_its_session_and_can_return_to_default(tmp_path, monkeypatch):
    import json
    import time

    monkeypatch.setattr(main.settings, "MOCK_MODE", True)
    monkeypatch.setattr(custom_corpus, "CUSTOM_CORPUS_ROOT", tmp_path)
    custom_corpus.save_uploaded_documents(
        approved_corpus.WORKSPACE_ID,
        [("default.txt", io.BytesIO(b"Default language training vocabulary and communication."))],
        topic_hint="default training", root=tmp_path,
    )
    index = json.loads((tmp_path / approved_corpus.WORKSPACE_ID / "index.json").read_text())
    index["source_folder_id"] = main.settings.APPROVED_DRIVE_FOLDER_ID
    monkeypatch.setattr(approved_corpus, "load_index", lambda: index)
    monkeypatch.setattr(main.settings, "ENABLE_APPROVED_DRIVE_CORPUS", True)
    client, other = TestClient(main.app), TestClient(main.app)
    assert "default.txt" in client.get("/ozel-korpus").text
    result = client.post("/ozel-korpus/upload", data={"topic_hint": "session warehouse safety"},
                         files={"files": ("personal.txt", b"Warehouse safety includes checking brakes and pedestrian zones.")})
    assert result.status_code == 200
    deadline = time.time() + 5
    while time.time() < deadline:
        result = client.get("/ozel-korpus/index-status")
        if "personal.txt" in result.text:
            break
        time.sleep(0.05)
    assert "personal.txt" in result.text and "default.txt" not in result.text
    assert "default.txt" in other.get("/ozel-korpus").text
    generated = client.post("/ozel-korpus/generate", data={"material_type": "simulation", "language": "fr"})
    if "session warehouse safety" not in generated.text:
        for _ in range(50):
            generated = client.get("/ozel-korpus/material-status", params={"material_type": "simulation", "language": "fr", "audience": "apprenants"})
            if "session warehouse safety" in generated.text:
                break
            time.sleep(0.05)
    assert "session warehouse safety" in generated.text
    restored = client.post("/ozel-korpus/use-default", follow_redirects=True)
    assert "default.txt" in restored.text and "personal.txt" not in restored.text


@pytest.mark.parametrize("path", ["/chat", "/chat/stream"])
def test_missing_approved_index_does_not_fall_back_to_legacy_chat(restricted, path):
    response = restricted.post(path, data={"message": "Bonjour", "language": "fr"})
    assert response.status_code == 200
    assert "Aucune autre source" in response.text


@pytest.mark.parametrize("path", ["/surec/process-map", "/surec/error-cards", "/surec/glossary", "/onay/review", "/simulasyon/start"])
def test_missing_approved_index_blocks_legacy_generators(restricted, path):
    response = restricted.post(path, data={"language": "fr"})
    assert response.status_code == 503
    assert "Aucune autre source" in response.text


def test_default_drive_corpus_keeps_file_picker(restricted):
    from starlette.requests import Request
    response = restricted.get("/ozel-korpus")
    assert "Corpus Drive par défaut" in response.text
    assert 'type="file"' in response.text
    request = Request({"type": "http", "method": "GET", "path": "/", "headers": []})
    assert main._custom_workspace_id(request) == approved_corpus.WORKSPACE_ID


def test_approved_mode_does_not_warm_legacy_simulation_cache(restricted, monkeypatch):
    monkeypatch.setattr(main, "_seed_pool_has_candidate", lambda *a: pytest.fail("Legacy seed pool was consulted"))
    main._maybe_ensure_sim_prefetch("fr")


def test_snapshot_rejects_wrong_checksum_and_path_traversal(tmp_path):
    archive = tmp_path / "snapshot.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        member = tarfile.TarInfo("../outside.txt")
        member.size = 1
        tar.addfile(member, io.BytesIO(b"x"))
    with pytest.raises(RuntimeError, match="checksum"):
        approved_corpus.extract_snapshot(archive, tmp_path / "restore", "0" * 64)
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    with pytest.raises(RuntimeError, match="archive member"):
        approved_corpus.extract_snapshot(archive, tmp_path / "restore", digest)
    assert not (tmp_path / "outside.txt").exists()


def test_wrong_folder_manifest_is_not_accepted(tmp_path, monkeypatch):
    import json
    index = tmp_path / "index.json"
    index.write_text(json.dumps({"source_folder_id": "another-folder"}))
    approved_corpus._read_index.cache_clear()
    with pytest.raises(RuntimeError, match="approved Drive folder"):
        approved_corpus._read_index(str(index))
