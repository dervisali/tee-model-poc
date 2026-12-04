from io import BytesIO
import time

from src import custom_corpus


def test_source_evidence_resolves_only_the_active_workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)
    monkeypatch.setattr(custom_corpus, "CUSTOM_CORPUS_ROOT", tmp_path)
    custom_corpus.save_uploaded_documents("first", [("first.txt", BytesIO(b"First corpus language teaching."))], root=tmp_path)
    custom_corpus.save_uploaded_documents("second", [("second.txt", BytesIO(b"Second corpus warehouse procedure."))], root=tmp_path)
    first = custom_corpus.get_custom_source_evidence("first", ["doc1_par0", "not-a-source"])
    second = custom_corpus.get_custom_source_evidence("second", ["doc1_par0"])
    assert len(first) == 1 and first[0]["filename"] == "first.txt"
    assert first[0]["excerpt"] == "First corpus language teaching."
    assert second[0]["filename"] == "second.txt"
    assert "First corpus" not in second[0]["excerpt"]


def _wait_until(predicate, timeout_s: float = 3.0):
    deadline = time.time() + timeout_s
    last = None
    while time.time() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(0.05)
    return last


def test_custom_corpus_infers_topic_and_isolates_workspaces(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)
    finance = BytesIO(
        b"Revenue recognition policy. Deferred revenue is recognized when performance obligations are satisfied."
    )
    health = BytesIO(
        b"Clinical triage protocol. Patients with fever and respiratory symptoms need rapid assessment."
    )

    summary_a = custom_corpus.save_uploaded_documents(
        "workspace-a",
        [("finance.txt", finance)],
        root=tmp_path,
    )
    summary_b = custom_corpus.save_uploaded_documents(
        "workspace-b",
        [("health.txt", health)],
        root=tmp_path,
    )

    assert "revenue" in summary_a["topic"]["label"]
    assert "clinical" in summary_b["topic"]["label"] or "triage" in summary_b["topic"]["label"]
    assert summary_a["vector_index"]["backend"] == "chroma"
    assert summary_a["vector_index"]["vector_count"] == 1
    assert summary_b["vector_index"]["path"] != summary_a["vector_index"]["path"]

    hits_a = custom_corpus.retrieve_custom_context("workspace-a", "revenue obligations", root=tmp_path)
    hits_b = custom_corpus.retrieve_custom_context("workspace-b", "revenue obligations", root=tmp_path)

    assert hits_a[0]["filename"] == "finance.txt"
    assert hits_a[0]["retrieval_backend"] == "vector"
    assert "Revenue recognition" in hits_a[0]["parent_text"]
    assert hits_b[0]["filename"] == "health.txt"
    assert hits_b[0]["retrieval_backend"] == "vector"
    assert "Revenue recognition" not in hits_b[0]["parent_text"]


def test_custom_material_uses_uploaded_topic_in_mock_mode(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)
    custom_corpus.save_uploaded_documents(
        "workspace",
        [("solar.md", BytesIO(b"Solar panels convert sunlight into electricity. Inverters manage grid connection."))],
        topic_hint="solar energy onboarding",
        root=tmp_path,
    )

    material = custom_corpus.generate_custom_material(
        "workspace",
        material_type="study_guide",
        audience="technicians",
        root=tmp_path,
    )

    assert material["konu"] == "solar energy onboarding"
    assert material["materyal_turu"] == "study_guide"
    assert material["kaynak_referanslari"]
    assert material["topic_status"] == "user_hint"


def test_custom_simulation_uses_domain_prompt_shape_and_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)
    custom_corpus.save_uploaded_documents(
        "workspace",
        [
            (
                "warehouse.txt",
                BytesIO(
                    b"Warehouse safety protocol requires forklift operators to inspect brakes, horns, "
                    b"and pedestrian zones before entering shared aisles."
                ),
            )
        ],
        topic_hint="warehouse safety",
        root=tmp_path,
    )

    simulation = custom_corpus.generate_custom_material(
        "workspace",
        material_type="simulation",
        audience="forklift operators",
        root=tmp_path,
    )

    assert simulation["materyal_turu"] == "simulation"
    assert simulation["konu"] == "warehouse safety"
    assert simulation["senaryo_basligi"]
    assert simulation["soru"]
    assert simulation["kaynak_referanslari"] == ["doc1_par0"]
    assert sum(1 for option in simulation["secenekler"] if option["dogru_mu"]) == 1
    assert all(option["geri_bildirim"] for option in simulation["secenekler"])


def test_custom_corpus_detects_relationships_between_uploaded_documents(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)

    summary = custom_corpus.save_uploaded_documents(
        "workspace",
        [
            (
                "forklift-policy.txt",
                BytesIO(
                    b"Forklift operators must complete inspection before entering the warehouse aisle. "
                    b"Inspection includes brakes, horn, and pedestrian zone checks."
                ),
            ),
            (
                "warehouse-incident.txt",
                BytesIO(
                    b"Warehouse incident reports show forklift pedestrian zone violations when inspection "
                    b"steps are skipped during shift handover."
                ),
            ),
        ],
        topic_hint="warehouse safety",
        root=tmp_path,
    )

    assert len(summary["document_profiles"]) == 2
    assert summary["document_relationships"]
    rel = summary["document_relationships"][0]
    assert rel["relation_type"] in {"shared_concepts", "strong_overlap"}
    assert {"forklift", "inspection", "warehouse"} & set(rel["shared_keywords"])


def test_custom_question_answer_uses_vector_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)
    custom_corpus.save_uploaded_documents(
        "workspace",
        [
            (
                "incident-response.txt",
                BytesIO(
                    b"Incident response requires triage, containment, evidence preservation, "
                    b"and escalation to the security lead."
                ),
            )
        ],
        topic_hint="incident response",
        root=tmp_path,
    )

    answer = custom_corpus.answer_custom_question(
        "workspace",
        "What steps are required for incident response?",
        root=tmp_path,
    )

    assert answer["konu"] == "incident response"
    assert "triage" in answer["cevap"].lower()
    assert answer["kaynak_referanslari"] == ["doc1_par0"]
    assert answer["ilgili_dosyalar"] == ["incident-response.txt"]
    assert answer["yetersiz_kanit"] is False


def test_custom_background_index_job_prefetches_first_simulation(tmp_path, monkeypatch):
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)

    job = custom_corpus.start_custom_index_job(
        "background-workspace",
        [
            (
                "safety.txt",
                BytesIO(
                    b"Runway safety procedure requires inspection, debris reporting, "
                    b"and escalation before aircraft movement resumes."
                ),
            )
        ],
        topic_hint="runway safety",
        root=tmp_path,
    )

    assert job["status"] in {"queued", "running"}
    status = _wait_until(
        lambda: (
            s if (s := custom_corpus.get_custom_index_status("background-workspace", root=tmp_path))["status"] == "complete"
            else None
        )
    )

    assert status is not None
    assert status["summary"]["topic"]["label"] == "runway safety"
    assert status["summary"]["vector_index"]["vector_count"] == 1

    warmed = _wait_until(
        lambda: custom_corpus.pop_ready_prefetched_material(
            "background-workspace",
            material_type="simulation",
            language="fr",
            audience="apprenants",
            root=tmp_path,
        )
    )

    assert warmed is not None
    assert warmed["materyal_turu"] == "simulation"
    assert warmed["konu"] == "runway safety"
    assert warmed["kaynak_referanslari"] == ["doc1_par0"]


def test_custom_generation_normalizes_sources_and_single_correct_answer():
    result = {
        "kaynak_referanslari": ["doc9_par9", "doc1_par1"],
        "secenekler": [
            {"id": "a", "dogru_mu": True, "kaynak_chunk_indeksleri": ["fake"]},
            {"id": "b", "dogru_mu": True, "kaynak_chunk_indeksleri": ["doc1_par0"]},
        ],
        "dogru_cevap_id": "b",
    }

    custom_corpus._normalize_material_sources(result, ["doc1_par0", "doc1_par1"])
    custom_corpus._normalize_simulation_answer(result)

    assert result["kaynak_referanslari"] == ["doc1_par1"]
    assert result["secenekler"][0]["kaynak_chunk_indeksleri"] == ["doc1_par0"]
    assert result["secenekler"][1]["kaynak_chunk_indeksleri"] == ["doc1_par0"]
    assert [option["dogru_mu"] for option in result["secenekler"]] == [False, True]
    assert result["dogru_cevap_id"] == "b"


def test_upload_rejected_while_index_job_active(tmp_path):
    import io
    import pytest
    from src import custom_corpus

    ws = "b3-ws"
    with custom_corpus._CUSTOM_LOCK:
        custom_corpus._INDEX_JOBS[ws] = {"job_id": "x", "status": "running"}
    try:
        with pytest.raises(ValueError):
            custom_corpus.start_custom_index_job(ws, [("a.txt", io.BytesIO(b"hello"))], root=tmp_path)
        assert not list(tmp_path.rglob("pending_uploads/*"))
    finally:
        with custom_corpus._CUSTOM_LOCK:
            custom_corpus._INDEX_JOBS.pop(ws, None)


def _hit(pid, fname):
    return {"parent_id": pid, "filename": fname}


def test_spread_hits_avoids_used_passages_and_spreads_documents():
    from src.custom_corpus import spread_hits

    hits = [_hit("a1", "A"), _hit("a2", "A"), _hit("a3", "A"), _hit("b1", "B"), _hit("c1", "C"), _hit("c2", "C")]
    picked = spread_hits(hits, used_ids={"a1"}, used_files={"A"}, k=4)
    ids = [h["parent_id"] for h in picked]
    assert "a1" not in ids
    assert ids[:2] == ["b1", "c1"]            # unused documents first, one passage each
    assert len(ids) == 4 and len(set(ids)) == 4


def test_spread_hits_falls_back_when_everything_was_used():
    from src.custom_corpus import spread_hits

    hits = [_hit("a1", "A"), _hit("a2", "A")]
    assert len(spread_hits(hits, {"a1", "a2"}, {"A"}, 2)) == 2


def test_generate_custom_simulation_steers_query_to_focus_topic(monkeypatch):
    from src import custom_corpus

    queries = []
    monkeypatch.setattr(custom_corpus, "_load_index", lambda *a, **k: {"topic": {"label": "FOS", "status": "ok"}})
    monkeypatch.setattr(custom_corpus, "retrieve_custom_context",
                        lambda ws, q, **k: queries.append(q) or [])
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)
    custom_corpus.generate_custom_simulation("ws", focus_topics=["Distinguer FOS et FLE", "  "])
    assert "Distinguer FOS et FLE" in queries[0]


def test_question_styles_mix_difficulty_and_types():
    from src.custom_corpus import QUESTION_STYLES, question_style

    first_ten = [question_style(i) for i in range(10)]
    assert {d for d, _ in first_ten} == {"basic", "intermediate", "advanced"}
    assert len({s for _, s in first_ten}) == len(QUESTION_STYLES)
    assert question_style(0) == question_style(len(QUESTION_STYLES))   # cycles
    assert question_style(-3) == question_style(0)                      # never indexes out of range


def test_generate_custom_simulation_reports_difficulty(monkeypatch):
    from src import custom_corpus

    monkeypatch.setattr(custom_corpus, "_load_index", lambda *a, **k: {"topic": {"label": "FOS", "status": "ok"}})
    monkeypatch.setattr(custom_corpus, "retrieve_custom_context", lambda *a, **k: [])
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", False)
    seen = {}

    def fake_llm(**kw):
        seen["prompt"] = kw["prompt"]
        return '{"soru": "q", "secenekler": [], "kaynak_referanslari": []}'

    monkeypatch.setattr(custom_corpus, "llm_generate", fake_llm)
    result = custom_corpus.generate_custom_simulation("ws", previous_questions=[{}, {}])
    assert result["difficulty"] == "basic" and "Difficulty: basic" in seen["prompt"]


def test_variation_changes_retrieval_focus_for_first_question(monkeypatch):
    from src import custom_corpus

    queries = []
    monkeypatch.setattr(custom_corpus, "_load_index", lambda *a, **k: {"topic": {"label": "FOS", "status": "ok"}})
    monkeypatch.setattr(custom_corpus, "retrieve_custom_context", lambda ws, q, **k: queries.append(q) or [])
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)
    for v in range(5):
        custom_corpus.generate_custom_simulation("ws", variation=v)
    assert len(set(queries)) == 5


def test_spread_hits_shuffle_varies_document_order_but_stays_valid():
    import random
    from src.custom_corpus import spread_hits

    hits = [_hit(f"{c}{i}", c) for c in "ABCDEF" for i in range(3)]
    firsts = {spread_hits(hits, set(), set(), 6, rng=random.Random(s))[0]["filename"] for s in range(30)}
    assert len(firsts) > 1                                   # different sessions open on different documents
    picked = spread_hits(hits, set(), set(), 6, rng=random.Random(1))
    assert len({h["filename"] for h in picked}) == 6         # still one passage per document first
