"""FastAPI frontend regression tests."""

import time
import pytest
from pathlib import Path

from fastapi.testclient import TestClient

import web.main as web_main
from web.main import app


def _reset_sim_cache():
    with web_main._SIM_LOCK:
        for bucket in web_main._SIM_CACHE.values():
            bucket.clear()
        for lang in list(web_main._SIM_FUTURES):
            web_main._SIM_FUTURES[lang] = None
        for lang in list(web_main._SIM_POOL_CURSOR):
            web_main._SIM_POOL_CURSOR[lang] = 0
    web_main.SIM_SESSIONS.clear()


def _scenario(n: int, *, title: str | None = None) -> dict:
    return {
        "senaryo_basligi": title or f"Scenario {n}",
        "durum_aciklamasi": f"Durum {n}",
        "soru": f"Soru {n}?",
        "secenekler": [
            {
                "id": "a",
                "metin": f"Doğru seçenek {n}",
                "dogru_mu": True,
                "geri_bildirim": f"Doğru gerekçe {n}",
                "sonuc": f"Doğru sonuç {n}",
            },
            {
                "id": "b",
                "metin": f"Tuzak seçenek {n}",
                "dogru_mu": False,
                "geri_bildirim": f"Tuzak açıklaması {n}",
                "sonuc": f"Yanlış sonuç {n}",
            },
        ],
        "ogrenme_hedefi": f"Zayıf konu {n}",
        "kaynak_chunk_indeksleri": [f"src_{n}"],
        "_confidence_status": "pending",
    }


def _wait_for_custom_summary(client: TestClient, timeout_s: float = 3.0):
    deadline = time.time() + timeout_s
    response = None
    while time.time() < deadline:
        response = client.get("/ozel-korpus/index-status")
        if response.status_code == 200 and "Sujet détecté :" in response.text:
            return response
        time.sleep(0.05)
    return response


def _wait_for_custom_material(client: TestClient, timeout_s: float = 3.0, audience: str = "inspectors"):
    deadline = time.time() + timeout_s
    response = None
    while time.time() < deadline:
        response = client.get(
            "/ozel-korpus/material-status",
            params={"material_type": "simulation", "language": "tr", "audience": audience},
        )
        if response.status_code == 200 and "Bonne réponse" in response.text:
            return response
        time.sleep(0.05)
    return response


def _upload_custom_text(client: TestClient, topic: str, filename: str, text: bytes):
    response = client.post(
        "/ozel-korpus/upload",
        data={"topic_hint": topic},
        files=[("files", (filename, text, "text/plain"))],
    )
    assert response.status_code == 200
    summary = _wait_for_custom_summary(client)
    assert summary is not None and summary.status_code == 200
    assert topic in summary.text
    return summary


def test_mobile_navigation_links_are_rendered():
    client = TestClient(app)

    response = client.get("/asistan")

    assert response.status_code == 200
    assert 'aria-label="Navigation mobile"' in response.text
    assert "md:hidden" in response.text
    assert "/ozel-korpus" in response.text
    assert "/simulasyon" in response.text
    assert "/onay" in response.text
    assert "Corpus personnalisé" in response.text
    assert "Simulation interactive" in response.text
    assert "Idée : Serhat Başkan" in response.text
    assert "Développement : Derviş Ali Çelik" in response.text


def test_model_option_ids_show_letters_and_keep_answer_submission(monkeypatch):
    _reset_sim_cache()
    question = _scenario(1)
    question["secenekler"][0]["id"] = "option_a"
    question["secenekler"][1]["id"] = "option_b"
    monkeypatch.setattr(web_main, "_get_or_generate_simulation", lambda *a, **k: question)
    monkeypatch.setattr(web_main, "_maybe_ensure_sim_prefetch", lambda *a, **k: None)
    client = TestClient(app)
    result = client.post("/simulasyon/start", data={"language": "fr"})
    assert '>A</span>' in result.text and '>B</span>' in result.text
    assert '>option_a</span>' not in result.text
    result = client.post("/simulasyon/answer", data={"option_id": "option_a"})
    assert "Bonne réponse" in result.text
    session = next(iter(web_main.SIM_SESSIONS.values()))
    assert session["answers"][0]["selected_id"] == "option_a"
    assert session["answers"][0]["selected_label"] == "A"
    _reset_sim_cache()



def test_long_simulation_finishes_after_selected_count_and_reset_keeps_count(monkeypatch):
    _reset_sim_cache()
    counter = iter(range(1, 30))
    monkeypatch.setattr(web_main, "_get_or_generate_simulation", lambda *a, **k: _scenario(next(counter)))
    monkeypatch.setattr(web_main, "_maybe_ensure_sim_prefetch", lambda *a, **k: None)
    client = TestClient(app)
    result = client.post("/simulasyon/start", data={"language": "fr", "question_count": 10})
    assert "Question 1/10" in result.text
    for number in range(1, 11):
        result = client.post("/simulasyon/answer", data={"option_id": "a"})
        if number < 10:
            assert "sim-summary" not in result.text
            result = client.post("/simulasyon/next")
            assert f"Question {number + 1}/10" in result.text
    assert "10/10" in result.text and "Session terminée" in result.text
    assert 'name="question_count" value="10"' in result.text
    result = client.post("/simulasyon/reset", data={"language": "fr", "question_count": 10})
    assert "Question 1/10" in result.text
    _reset_sim_cache()



def test_custom_simulation_discards_duplicate_questions(monkeypatch):
    monkeypatch.setattr(web_main.settings, "MOCK_MODE", False)
    first, second = _scenario(1), _scenario(2)
    candidates = iter([first, second])
    monkeypatch.setattr(web_main, "_custom_simulation_question", lambda *a, **k: next(candidates))
    session = web_main._new_sim_session("fr", first, source="custom_corpus", custom_workspace_id="owned")
    web_main._refill_sim_session(session)
    assert session["questions"] == [first, second]


def test_invalid_simulation_length_rejected_before_generation(monkeypatch):
    monkeypatch.setattr(web_main, "_get_or_generate_simulation", lambda *a, **k: pytest.fail("Unexpected generation"))
    client = TestClient(app)
    assert client.post("/simulasyon/start", data={"question_count": 10000}).status_code == 422


def test_custom_corpus_upload_and_generate_flow(monkeypatch, tmp_path):
    import src.custom_corpus as custom_corpus

    monkeypatch.setattr(custom_corpus, "CUSTOM_CORPUS_ROOT", tmp_path)
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)

    client = TestClient(app)
    page = client.get("/ozel-korpus")

    assert page.status_code == 200
    assert "Téléverser un dossier documentaire" in page.text
    assert 'name="language"' in page.text
    assert '<option value="fr">FR</option>' in page.text
    assert 'value="apprenants"' in page.text

    upload = client.post(
        "/ozel-korpus/upload",
        data={"topic_hint": "airport safety training"},
        files=[
            ("files", ("safety.txt", b"Runway inspection prevents foreign object debris incidents.", "text/plain")),
            ("files", ("incident.txt", b"Incident reports mention runway inspection gaps and debris escalation.", "text/plain")),
        ],
    )

    assert upload.status_code == 200
    assert "Index en préparation" in upload.text
    assert "Indexation en arrière-plan" in upload.text

    summary = _wait_for_custom_summary(client)

    assert summary is not None
    assert summary.status_code == 200
    assert "airport safety training" in summary.text
    assert "safety.txt" in summary.text
    assert "Relations entre documents" in summary.text

    generated = client.post(
        "/ozel-korpus/generate",
        data={"material_type": "study_guide", "language": "tr", "audience": "inspectors"},
    )

    assert generated.status_code == 200
    assert "airport safety training" in generated.text
    assert "doc1_par0" in generated.text

    simulation = client.post(
        "/ozel-korpus/generate",
        data={"material_type": "simulation", "language": "tr", "audience": "inspectors"},
    )

    assert simulation.status_code == 200
    if "Simulation en préparation" in simulation.text:
        simulation = _wait_for_custom_material(client)
        assert simulation is not None
        assert simulation.status_code == 200
    assert "airport safety training karar simülasyonu" in simulation.text
    assert "Bonne réponse" in simulation.text
    assert "doc1_par0" in simulation.text

    answer = client.post(
        "/ozel-korpus/ask",
        data={"question": "What prevents debris incidents?", "language": "tr"},
    )

    assert answer.status_code == 200
    assert "Réponse du corpus" in answer.text
    assert "Runway inspection" in answer.text or "debris" in answer.text
    assert "doc1_par0" in answer.text


def test_custom_routes_default_to_french(monkeypatch, tmp_path):
    import src.custom_corpus as custom_corpus

    monkeypatch.setattr(custom_corpus, "CUSTOM_CORPUS_ROOT", tmp_path)
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)

    client = TestClient(app)
    client.get("/ozel-korpus")
    client.post(
        "/ozel-korpus/upload",
        data={"topic_hint": "formation DELF B2"},
        files=[("files", ("grille.txt", b"La copie blanche recoit zero point.", "text/plain"))],
    )
    summary = _wait_for_custom_summary(client)
    assert summary is not None and summary.status_code == 200

    generated = client.post("/ozel-korpus/generate", data={"material_type": "study_guide"})
    assert generated.status_code == 200
    assert "formation DELF B2" in generated.text
    assert "apprenants" in generated.text

    answer = client.post("/ozel-korpus/ask", data={"question": "Que reçoit une copie blanche ?"})
    assert answer.status_code == 200
    assert "Réponse du corpus" in answer.text
    assert "doc1_par0" in answer.text


def test_simulation_page_uses_uploaded_custom_corpus(monkeypatch, tmp_path):
    import src.custom_corpus as custom_corpus

    _reset_sim_cache()
    monkeypatch.setattr(custom_corpus, "CUSTOM_CORPUS_ROOT", tmp_path)
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)

    client = TestClient(app)
    client.get("/ozel-korpus")
    client.post(
        "/ozel-korpus/upload",
        data={"topic_hint": "formation incendie"},
        files=[
            (
                "files",
                (
                    "incendie.txt",
                    b"Le protocole incendie exige de verifier les issues, declencher l'alarme et guider les apprenants.",
                    "text/plain",
                ),
            )
        ],
    )
    summary = _wait_for_custom_summary(client)
    assert summary is not None and "formation incendie" in summary.text

    page = client.get("/simulasyon")
    assert page.status_code == 200
    assert "Cette session utilisera votre corpus personnalisé" in page.text
    assert "formation incendie" in page.text

    response = client.post("/simulasyon/start", data={"language": "fr"})
    assert response.status_code == 200
    assert "formation incendie" in response.text
    assert "doc1_par0" in response.text

    session = next(iter(web_main.SIM_SESSIONS.values()))
    assert session["source"] == "custom_corpus"
    assert session["custom_workspace_id"]
    _reset_sim_cache()


def test_new_upload_replaces_previous_corpus_across_pages(monkeypatch, tmp_path):
    import src.custom_corpus as custom_corpus

    _reset_sim_cache()
    monkeypatch.setattr(custom_corpus, "CUSTOM_CORPUS_ROOT", tmp_path)
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)

    client = TestClient(app)
    client.get("/ozel-korpus")
    _upload_custom_text(
        client,
        "ancien corpus alpha",
        "alpha.txt",
        b"Alpha runway procedure says inspect debris and close the runway.",
    )
    first = client.post("/simulasyon/start", data={"language": "fr"})
    assert first.status_code == 200
    assert "ancien corpus alpha" in first.text

    _upload_custom_text(
        client,
        "nouveau corpus beta",
        "beta.txt",
        b"Beta laboratory protocol requires masks, gloves, and sterile disposal before opening samples.",
    )

    process = client.post("/surec/process-map", data={"language": "fr"})
    assert process.status_code == 200
    assert "nouveau corpus beta" in process.text
    assert "ancien corpus alpha" not in process.text
    assert "doc1_par0" in process.text

    simulation_page = client.get("/simulasyon")
    assert "nouveau corpus beta" in simulation_page.text
    assert "ancien corpus alpha" not in simulation_page.text

    simulation = client.post("/simulasyon/start", data={"language": "fr"})
    assert simulation.status_code == 200
    assert "nouveau corpus beta" in simulation.text
    assert "ancien corpus alpha" not in simulation.text
    assert "doc1_par0" in simulation.text

    answer = client.post("/chat", data={"message": "Quel équipement est requis ?", "language": "fr"})
    assert answer.status_code == 200
    assert "masks" in answer.text.lower() or "gloves" in answer.text.lower()
    assert "runway" not in answer.text.lower()
    _reset_sim_cache()


def test_custom_simulation_advances_to_second_question(monkeypatch, tmp_path):
    import src.custom_corpus as custom_corpus

    _reset_sim_cache()
    monkeypatch.setattr(custom_corpus, "CUSTOM_CORPUS_ROOT", tmp_path)
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)

    client = TestClient(app)
    client.get("/ozel-korpus")
    _upload_custom_text(
        client,
        "français langue enseignement",
        "cours.txt",
        (
            b"French class procedure says learners must read the text, identify vocabulary, "
            b"answer comprehension questions, and justify each response with evidence."
        ),
    )

    first = client.post("/simulasyon/start", data={"language": "fr"})
    assert first.status_code == 200
    assert "Soru 1/5" in first.text or "Question 1/5" in first.text
    assert "Simülasyon sorusu hazırlanamadı" not in first.text

    answered = client.post("/simulasyon/answer", data={"option_id": "a"})
    assert answered.status_code == 200
    assert "Question suivante" in answered.text

    second = client.post("/simulasyon/next")
    assert second.status_code == 200
    assert "Soru 2/5" in second.text or "Question 2/5" in second.text
    assert "Simülasyon sorusu hazırlanamadı" not in second.text
    assert "Corpus personnalisé" in second.text
    assert "doc1_par0" in second.text
    _reset_sim_cache()


def test_custom_corpora_are_isolated_between_browser_sessions(monkeypatch, tmp_path):
    import src.custom_corpus as custom_corpus

    _reset_sim_cache()
    monkeypatch.setattr(custom_corpus, "CUSTOM_CORPUS_ROOT", tmp_path)
    monkeypatch.setattr(custom_corpus.settings, "MOCK_MODE", True)

    client_a = TestClient(app)
    client_b = TestClient(app)
    client_a.get("/ozel-korpus")
    client_b.get("/ozel-korpus")

    _upload_custom_text(
        client_a,
        "corpus session rouge",
        "rouge.txt",
        b"Rouge document mentions red badges and red checklist only.",
    )
    _upload_custom_text(
        client_b,
        "corpus session bleu",
        "bleu.txt",
        b"Bleu document mentions blue badges and blue checklist only.",
    )

    sim_a = client_a.get("/simulasyon")
    sim_b = client_b.get("/simulasyon")

    assert "corpus session rouge" in sim_a.text
    assert "corpus session bleu" not in sim_a.text
    assert "corpus session bleu" in sim_b.text
    assert "corpus session rouge" not in sim_b.text
    _reset_sim_cache()


def test_simulation_feedback_uses_text_content_not_inner_html():
    template = Path("web/templates/partials/simulation.html").read_text(encoding="utf-8")

    assert "feedback.textContent = this.dataset.feedback || ''" in template
    assert "document.createTextNode(this.dataset.sonuc || '')" in template
    assert "fb.replaceChildren(panel)" in template
    assert "fb.innerHTML" not in template


def test_fast_simulation_generation_uses_deferred_confidence(monkeypatch):
    calls = []

    def fake_generate_simulation_scenario(**kwargs):
        calls.append(kwargs)
        return {"senaryo_basligi": "Hızlı senaryo", "secenekler": []}

    monkeypatch.setattr(
        "src.generators.generate_simulation_scenario",
        fake_generate_simulation_scenario,
    )

    out = web_main._generate_fast_simulation("tr")

    assert out["senaryo_basligi"] == "Hızlı senaryo"
    assert calls == [{"language": "tr", "defer_confidence": True, "top_k": 5}]


def test_simulation_post_serves_cached_scenario(monkeypatch):
    _reset_sim_cache()


def test_simulation_cold_start_uses_seed_pool_before_live_generation(monkeypatch):
    _reset_sim_cache()
    generated = []

    def fail_generate(language):
        generated.append(language)
        raise AssertionError("seed pool should be used before live generation")

    monkeypatch.setattr(web_main, "_generate_fast_simulation", fail_generate)
    monkeypatch.setattr(web_main, "_ensure_sim_prefetch", lambda language: None)

    out = web_main._get_or_generate_simulation("tr")

    assert out["pool_id"] == "seed-tr-b2-po-criteria"
    assert out["_confidence_status"] == "pool_pending"
    assert out["kaynak_chunk_indeksleri"]
    assert generated == []
    _reset_sim_cache()
    generated = []

    def fail_generate(language):
        generated.append(language)
        raise AssertionError("cached scenario should avoid live generation")

    monkeypatch.setattr(web_main, "_generate_fast_simulation", fail_generate)
    monkeypatch.setattr(web_main, "_ensure_sim_prefetch", lambda language: None)
    with web_main._SIM_LOCK:
        web_main._SIM_CACHE["tr"].append(
            (
                9999999999.0,
                {
                    "senaryo_basligi": "Cached",
                    "durum_aciklamasi": "Durum",
                    "soru": "Soru?",
                    "secenekler": [
                        {
                            "id": "a",
                            "metin": "Doğru",
                            "dogru_mu": True,
                            "geri_bildirim": "İyi",
                            "sonuc": "Tamam",
                        }
                    ],
                    "ogrenme_hedefi": "Hedef",
                    "kaynak_chunk_indeksleri": ["p1"],
                },
            )
        )

    client = TestClient(app)
    response = client.post("/simulasyon", data={"language": "tr"})

    assert response.status_code == 200
    assert "Cached" in response.text
    assert generated == []
    _reset_sim_cache()


def test_simulation_page_open_does_not_prefetch_when_pool_exists(monkeypatch):
    _reset_sim_cache()
    generated = []

    def fail_prefetch(language):
        generated.append(language)
        raise AssertionError("opening the page should not start live generation")

    monkeypatch.setattr(web_main, "_ensure_sim_prefetch", fail_prefetch)

    client = TestClient(app)
    response = client.get("/simulasyon")

    assert response.status_code == 200
    assert generated == []
    _reset_sim_cache()


def test_simulation_session_tracks_answer_progress_and_summary(monkeypatch):
    _reset_sim_cache()
    queue = [_scenario(i) for i in range(1, 6)]

    def next_scenario(language, **_kwargs):
        assert language == "tr"
        return queue.pop(0)

    monkeypatch.setattr(web_main, "_get_or_generate_simulation", next_scenario)
    monkeypatch.setattr(web_main, "_ensure_sim_prefetch", lambda language: None)

    client = TestClient(app)
    response = client.post("/simulasyon/start", data={"language": "tr"})

    assert response.status_code == 200
    assert "Soru 1/5" in response.text
    assert "Uzman incelemesi bekliyor" in response.text
    assert "src_1" in response.text

    response = client.post("/simulasyon/answer", data={"option_id": "b"})
    assert "Yanlış yanıt" in response.text
    assert "Beklenen gerekçe" in response.text
    assert "Tuzak açıklaması 1" in response.text

    for i in range(2, 6):
        response = client.post("/simulasyon/next")
        assert f"Soru {i}/5" in response.text
        response = client.post("/simulasyon/answer", data={"option_id": "a"})

    assert "Pratik oturumu tamamlandı" in response.text
    assert "Sonuç: 4/5 doğru" in response.text
    assert "Zayıf konu 1" in response.text
    assert "src_5" in response.text
    _reset_sim_cache()


def test_simulation_session_uses_distinct_generated_questions(monkeypatch):
    _reset_sim_cache()
    queue = [_scenario(i, title=f"Unique Scenario {i}") for i in range(1, 6)]

    monkeypatch.setattr(web_main, "_get_or_generate_simulation", lambda language, **_kwargs: queue.pop(0))
    monkeypatch.setattr(web_main, "_ensure_sim_prefetch", lambda language: None)

    client = TestClient(app)
    response = client.post("/simulasyon/start", data={"language": "tr"})
    titles = ["Unique Scenario 1"]

    for i in range(2, 6):
        client.post("/simulasyon/answer", data={"option_id": "a"})
        response = client.post("/simulasyon/next")
        titles.append(f"Unique Scenario {i}")
        assert f"Unique Scenario {i}" in response.text

    session = next(iter(web_main.SIM_SESSIONS.values()))
    actual_titles = [q["senaryo_basligi"] for q in session["questions"]]
    assert actual_titles == titles
    assert len(actual_titles) == len(set(actual_titles))
    _reset_sim_cache()


def test_simulation_option_matching_is_case_insensitive():
    question = _scenario(1)
    question["secenekler"][0]["id"] = "A1"

    assert web_main._find_option(question, "a1")["metin"] == "Doğru seçenek 1"


def test_simulation_seed_pool_sources_exist_in_corpus():
    import json

    parents = json.loads(Path("chroma_db/parents.json").read_text(encoding="utf-8"))
    pool = web_main._load_sim_seed_pool()["tr"]

    assert len(pool) >= 5
    for scenario in pool:
        assert scenario["validation_status"] == "generated_pending_expert"
        assert scenario["kaynak_chunk_indeksleri"]
        missing = [src for src in scenario["kaynak_chunk_indeksleri"] if src not in parents]
        assert missing == []


def test_sim_result_claimed_by_waiter_is_not_cached_again(monkeypatch):
    """B4: a result returned to a waiting caller must not also land in the cache."""
    import threading
    from concurrent.futures import Future
    from web import main

    main._SIM_CACHE["fr"].clear()
    main._SIM_CLAIMED.clear()
    monkeypatch.setattr(main, "_get_seed_simulation", lambda *a, **k: None)
    monkeypatch.setattr(main, "_maybe_ensure_sim_prefetch", lambda *a, **k: None)
    scenario = {"senaryo_basligi": "t", "kaynak_chunk_indeksleri": [1]}
    fut: Future = Future()
    main._SIM_FUTURES["fr"] = fut
    fut.add_done_callback(lambda f: main._sim_prefetch_done("fr", f))

    started = threading.Event()
    out = {}

    def waiter():
        started.set()
        out["r"] = main._get_or_generate_simulation("fr")

    t = threading.Thread(target=waiter)
    t.start()
    started.wait()
    fut.set_result(scenario)
    t.join(5)
    assert out["r"] is scenario
    assert len(main._SIM_CACHE["fr"]) == 0
    assert not main._SIM_CLAIMED


def test_sim_sessions_are_evicted_by_age_and_count(monkeypatch):
    import time
    from web import main

    main.SIM_SESSIONS.clear()
    now = time.time()
    main.SIM_SESSIONS["old"] = {"started_at": now - main.SIM_SESSION_TTL_S - 10}
    monkeypatch.setattr(main, "SIM_SESSIONS_MAX", 2)
    for i in range(4):
        main.SIM_SESSIONS[f"s{i}"] = {"started_at": now - 4 + i}
    main._evict_sim_sessions(now)
    assert set(main.SIM_SESSIONS) == {"s2", "s3"}
    main.SIM_SESSIONS.clear()


def test_job_queue_prunes_finished_and_zero_timeout_returns(monkeypatch):
    import time
    from src import job_queue

    jid = job_queue.submit_job(lambda: 1)
    assert job_queue.wait_for_job(jid, timeout=5)["status"] == "done"
    # timeout=0 must return immediately rather than wait forever
    never = job_queue.submit_job(time.sleep, 0.3)
    assert job_queue.wait_for_job(never, timeout=0)["status"] in ("queued", "running", "done")
    with job_queue._lock:
        job_queue._jobs[jid]["completed_at"] = time.time() - job_queue._FINISHED_TTL_S - 1
    job_queue.submit_job(lambda: 2)
    assert job_queue.get_status(jid)["status"] == "unknown"


def test_custom_simulation_evidence_failure_returns_error_not_exception(monkeypatch):
    import src.custom_corpus as custom_corpus

    material = {"soru": "q", "secenekler": [{"id": "a", "metin": "x", "dogru_mu": True}],
                "kaynak_referanslari": ["p1"]}
    monkeypatch.setattr(custom_corpus, "pop_ready_prefetched_material", lambda *a, **k: material)

    def boom(*a, **k):
        raise RuntimeError("chroma unavailable")

    monkeypatch.setattr(custom_corpus, "get_custom_source_evidence", boom)
    result = web_main._custom_simulation_question("ws", language="fr")
    assert "hata" in result


def test_ensure_sim_prefetch_does_not_deadlock_on_instantly_finished_future(monkeypatch):
    """add_done_callback runs synchronously for a finished future; it must not run under _SIM_LOCK."""
    import threading

    _reset_sim_cache()
    monkeypatch.setattr(web_main, "_generate_fast_simulation", lambda lang: {"senaryo_basligi": "t"})
    done = threading.Event()

    def run():
        # Let the worker finish first so the callback fires inline in add_done_callback.
        orig = web_main._SIM_EXECUTOR.submit

        def submit(fn, *a):
            fut = orig(fn, *a)
            fut.result(timeout=5)
            return fut

        monkeypatch.setattr(web_main._SIM_EXECUTOR, "submit", submit)
        web_main._ensure_sim_prefetch("fr")
        done.set()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    assert done.wait(5), "deadlock: callback ran while _SIM_LOCK was held"
    _reset_sim_cache()


def _finished_custom_session(sid_client, wrong=True):
    """Create a completed custom-corpus session with one wrong answer; returns its sid."""
    import time as _t

    sid = "weaksid-0001"
    q = _scenario(1)
    session = web_main._new_sim_session("fr", q, source="custom_corpus", custom_workspace_id="ws-weak", question_count=5)
    session["answers"] = [
        {"correct": not (wrong and i == 0), "title": f"T{i}", "learning_objective": f"Objectif {i}",
         "question_index": i}
        for i in range(5)
    ]
    session["completed_at"] = _t.time()
    web_main.SIM_SESSIONS[sid] = session
    sid_client.cookies.set("sid", sid)
    return sid


def test_practice_weak_starts_session_focused_on_wrong_topics(monkeypatch):
    seen = {}

    def fake(workspace_id, *, language, audience="apprenants", previous_questions=None, focus_topics=None):
        seen["topics"] = focus_topics
        return _scenario(7)

    monkeypatch.setattr(web_main, "_custom_simulation_question", fake)
    monkeypatch.setattr(web_main, "_maybe_ensure_sim_prefetch", lambda *a, **k: None)
    client = TestClient(app)
    sid = _finished_custom_session(client)
    r = client.post("/simulasyon/practice-weak", data={"question_count": "5"})
    assert r.status_code == 200
    assert seen["topics"] == ["Objectif 0"]
    session = web_main.SIM_SESSIONS[sid]
    assert session["focus_topics"] == ["Objectif 0"] and session["answers"] == []
    web_main.SIM_SESSIONS.pop(sid, None)


def test_practice_weak_rejected_without_weak_topics_or_with_bad_count():
    client = TestClient(app)
    sid = _finished_custom_session(client, wrong=False)
    assert client.post("/simulasyon/practice-weak", data={"question_count": "5"}).status_code == 409
    assert client.post("/simulasyon/practice-weak", data={"question_count": "7"}).status_code == 422
    web_main.SIM_SESSIONS.pop(sid, None)
    fresh = TestClient(app)
    assert fresh.post("/simulasyon/practice-weak", data={"question_count": "5"}).status_code == 409


def test_summary_shows_practice_button_only_for_custom_sessions_with_weak_topics():
    client = TestClient(app)
    sid = _finished_custom_session(client)
    html = client.post("/simulasyon/current").text
    assert "/simulasyon/practice-weak" in html
    web_main.SIM_SESSIONS[sid]["source"] = "official"
    assert "/simulasyon/practice-weak" not in client.post("/simulasyon/current").text
    web_main.SIM_SESSIONS.pop(sid, None)


def test_remedial_first_question_accepts_no_prior_question_history(monkeypatch):
    from src import custom_corpus
    calls = []
    monkeypatch.setattr(custom_corpus, "generate_custom_simulation", lambda *a, **k: calls.append(k) or {"hata": "expected-test-result"})
    result = web_main._custom_simulation_question("owned", language="fr", focus_topics=["Vocabulary"])
    assert result == {"hata": "expected-test-result"}
    assert calls[0]["previous_questions"] == []
    assert calls[0]["focus_topics"] == ["Vocabulary"]


def test_difficulty_label_is_rendered_and_unknown_values_are_dropped(monkeypatch):
    import src.custom_corpus as cc  # noqa: F401

    q = web_main._custom_sim_to_session_question({"soru": "q", "difficulty": "advanced", "secenekler": []})
    assert q["difficulty"] == "advanced"
    assert web_main._custom_sim_to_session_question({"soru": "q", "difficulty": "<script>"})["difficulty"] is None

    scenario = _scenario(3)
    scenario["difficulty"] = "advanced"
    scenario["_confidence_status"] = "custom_corpus"
    _reset_sim_cache()
    monkeypatch.setattr(web_main, "_get_or_generate_simulation", lambda *a, **k: scenario)
    monkeypatch.setattr(web_main, "_maybe_ensure_sim_prefetch", lambda *a, **k: None)
    client = TestClient(app)
    html = client.post("/simulasyon/start", data={"language": "fr"}).text
    assert "Niveau avancé" in html
    _reset_sim_cache()


def test_warmup_is_noop_when_approved_corpus_disabled_and_never_raises(monkeypatch):
    monkeypatch.setattr(web_main.settings, "ENABLE_APPROVED_DRIVE_CORPUS", False)
    web_main._warm_approved_corpus()  # no-op, no exception

    monkeypatch.setattr(web_main.settings, "ENABLE_APPROVED_DRIVE_CORPUS", True)
    import src.approved_corpus as ac

    monkeypatch.setattr(ac, "load_index", lambda: (_ for _ in ()).throw(RuntimeError("corpus missing")))
    web_main._warm_approved_corpus()  # failure is swallowed (logged), startup must not break


def test_warmup_runs_on_app_startup(monkeypatch):
    calls = []
    monkeypatch.setattr(web_main, "_warm_approved_corpus", lambda: calls.append(1))
    with TestClient(app):
        pass
    import time as _t
    deadline = _t.time() + 2
    while not calls and _t.time() < deadline:
        _t.sleep(0.01)
    assert calls


def test_first_custom_question_without_prefetch_uses_random_variation(monkeypatch):
    import src.custom_corpus as cc

    seen = {}
    monkeypatch.setattr(cc, "pop_ready_prefetched_material", lambda *a, **k: None)

    def fake_generate(ws, **kw):
        seen.update(kw)
        return {"hata": "stop"}

    monkeypatch.setattr(cc, "generate_custom_simulation", fake_generate)
    web_main._custom_simulation_question("ws", language="fr")
    assert seen["variation"] in range(5)


def test_malformed_sid_cookie_is_replaced_and_oversized_option_rejected():
    client = TestClient(app)
    for bad in ("../../etc/passwd", "x" * 200, "a b", "short"):
        request = type("R", (), {"cookies": {"sid": bad}})()
        sid = web_main._sid(request)
        assert sid != bad and web_main._SID_RE.fullmatch(sid)
    good = type("R", (), {"cookies": {"sid": "abcdef0123456789"}})()
    assert web_main._sid(good) == "abcdef0123456789"
    assert client.post("/simulasyon/answer", data={"option_id": "a" * 65}).status_code == 422
