"""
DELF/DALF Sınavcı-Düzeltici Asistanı — FastAPI + HTMX + Tailwind front-end.

Server-rendered UI that reuses the Python backend in `src/` directly (no API
layer, one deployable service). Run:

    MOCK_MODE=true python3 -m uvicorn web.main:app --reload --port 8000
"""
from __future__ import annotations

import html
from contextlib import asynccontextmanager
import hashlib
import json
import logging
import random
import re
import sys
import threading
import time
import uuid
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

from markupsafe import Markup

REPO = Path(__file__).resolve().parent.parent
STATIC_VERSION = hashlib.sha256(b"".join(
    (REPO / "web" / "static" / name).read_bytes() for name in ("app.css", "tailwind.css")
)).hexdigest()[:12]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from fastapi import FastAPI, File, Form, Request, UploadFile  # noqa: E402
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from fastapi.templating import Jinja2Templates  # noqa: E402

from src.config import settings  # noqa: E402
from src.chatbot import chat_stream  # noqa: E402

# In-memory, per-session chat history (demo scope; capped). Keyed by the `sid`
# cookie. Format matches src.chatbot: [{"role": "user"|"assistant", "content"}].
HISTORY: dict[str, list[dict]] = {}
HISTORY_CAP = 12
STREAM_SEP = "\x1e"

SIM_CACHE_MAX = 3
SIM_SESSION_SIZE = 5
SIM_SESSION_LENGTHS = (5, 10, 15)
SIM_PREFETCH_TTL_S = 900
SIM_POST_WAIT_S = 45
CUSTOM_MATERIAL_PREFETCH_WAIT_S = 0.75
SIM_POOL_PATH = REPO / "web" / "data" / "simulation_seed_pool.json"
_SIM_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sim-prefetch")
_SIM_CACHE: dict[str, deque[tuple[float, dict]]] = {"tr": deque(), "fr": deque()}
_SIM_FUTURES: dict[str, Future | None] = {"tr": None, "fr": None}
_SIM_POOL_CURSOR: dict[str, int] = {"tr": 0, "fr": 0}
_SIM_LOCK = threading.Lock()
# B4: futures whose result was handed straight to a waiting caller; their
# done-callback must not also put the result into the shared cache.
_SIM_CLAIMED: set[Future] = set()
SIM_SESSIONS: dict[str, dict] = {}
SIM_SESSION_TTL_S = 6 * 3600
SIM_SESSIONS_MAX = 1000


def _evict_sim_sessions(now: float | None = None) -> None:
    """B6: bound SIM_SESSIONS by age and count (oldest first)."""
    now = now or time.time()
    for sid in [
        k for k, v in list(SIM_SESSIONS.items())
        if now - float(v.get("started_at") or 0) > SIM_SESSION_TTL_S
    ]:
        SIM_SESSIONS.pop(sid, None)
    excess = len(SIM_SESSIONS) - SIM_SESSIONS_MAX
    if excess > 0:
        for sid, _ in sorted(
            list(SIM_SESSIONS.items()), key=lambda kv: float(kv[1].get("started_at") or 0)
        )[:excess]:
            SIM_SESSIONS.pop(sid, None)


def _warm_approved_corpus() -> None:
    """Load the approved corpus' HNSW index before the first user request.

    The first query after a cold start otherwise pays the index load (~15-25 s on the
    full snapshot). Uses a zero vector, so no embedding API call and no cost.
    """
    try:
        if not settings.ENABLE_APPROVED_DRIVE_CORPUS:
            return
        from src.approved_corpus import WORKSPACE_ID, load_index
        from src.custom_corpus import _get_custom_collection

        vectors = load_index().get("vector_index") or {}
        collection = _get_custom_collection(WORKSPACE_ID, vector_path=vectors.get("path"),
                                            version_id=vectors.get("version_id"))
        collection.query(query_embeddings=[[0.0] * int(vectors.get("embedding_dimension") or settings.EMBEDDING_DIMENSION)],
                         n_results=1)
        logging.getLogger(__name__).info("Approved corpus index warmed")
    except Exception:  # noqa: BLE001 - warm-up is best-effort and must never block startup
        logging.getLogger(__name__).warning("Approved corpus warm-up failed", exc_info=True)


@asynccontextmanager
async def _lifespan(_app):
    threading.Thread(target=_warm_approved_corpus, name="corpus-warmup", daemon=True).start()
    yield


app = FastAPI(title="Assistant examinateur DELF/DALF", lifespan=_lifespan)

TEMPLATES = Jinja2Templates(directory=str(REPO / "web" / "templates"))
app.mount("/static", StaticFiles(directory=str(REPO / "web" / "static")), name="static")

EXAMPLES = [
    "Comment résoudre un désaccord lors de la double correction ?",
    "Qu’est-ce que l’effet de halo dans l’évaluation ?",
    "Quels critères évalue-t-on en production orale DELF B2 ?",
]

# slug -> (heading, subheading) for the not-yet-rebuilt tabs (internal/dev tools)
STUBS = {
    "optimizer": ("Optimiseur de prompts", "Variantes A/B et scores du juge LLM"),
    "veritabani": ("Explorateur de base", "Recherche et inspection des fragments du corpus"),
    "veri": ("Import & traitement", "Téléversement, segmentation et vectorisation des documents"),
}


def _lang(language: str) -> str:
    return language if language in ("tr", "fr") else "tr"


_CITE = re.compile(r"\[Kaynak:\s*([^\]]+)\]")
_BOLD = re.compile(r"\*\*(.+?)\*\*", re.S)
_ITAL = re.compile(r"(?<!\w)_(.+?)_(?!\w)", re.S)


def render_answer(text: str) -> Markup:
    """Minimal, safe markdown→HTML for assistant answers (no markdown dep).

    Escapes first (the text is LLM-generated), then renders bold/italic,
    turns inline [Kaynak: file — id] markers into chips, and splits paragraphs.
    """
    s = html.escape(text.strip())
    s = _CITE.sub(lambda m: f'<span class="cite-chip">{m.group(1).strip()}</span>', s)
    s = _BOLD.sub(r"<strong>\1</strong>", s)
    s = _ITAL.sub(r"<em>\1</em>", s)
    paras = [p.strip().replace("\n", "<br>") for p in re.split(r"\n\s*\n", s) if p.strip()]
    return Markup("".join(f"<p>{p}</p>" for p in paras) or "<p></p>")


def base_ctx(request: Request, active: str) -> dict:
    return {
        "request": request,
        "active": active,
        "static_version": STATIC_VERSION,
        "mock_mode": settings.MOCK_MODE,
        "model": settings.GENERATION_MODEL,
        "approved_drive_enabled": settings.ENABLE_APPROVED_DRIVE_CORPUS,
        "approved_source_url": "https://drive.google.com/drive/folders/" + settings.APPROVED_DRIVE_FOLDER_ID,
    }


@app.get("/", response_class=HTMLResponse)
def home() -> RedirectResponse:
    return RedirectResponse("/asistan")


_SID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def _sid(request: Request) -> str:
    """Session id from the cookie, or a fresh one if it is absent or malformed."""
    sid = request.cookies.get("sid")
    return sid if sid and _SID_RE.fullmatch(sid) else uuid.uuid4().hex


def _remember(hist: list[dict], user_text: str, answer: str) -> None:
    hist.append({"role": "user", "content": user_text})
    hist.append({"role": "assistant", "content": answer})
    del hist[:-HISTORY_CAP]


def _set_sid_cookie(response, sid: str, request: Request):
    """Keep the session identifier HTTP-only and secure in production."""
    response.set_cookie(
        "sid",
        sid,
        httponly=True,
        secure=request.url.scheme == "https",
        samesite="lax",
        max_age=86400,
    )
    return response


@app.get("/asistan", response_class=HTMLResponse)
def asistan(request: Request) -> HTMLResponse:
    ctx = base_ctx(request, "asistan")
    ctx["examples"] = EXAMPLES
    resp = TEMPLATES.TemplateResponse(request, "asistan.html", ctx)
    return _set_sid_cookie(resp, _sid(request), request)


@app.post("/chat", response_class=HTMLResponse)
def chat(request: Request, message: str = Form(...), language: str = Form("fr")) -> HTMLResponse:
    """Non-streaming fallback (kept for no-JS / progressive enhancement)."""
    sid = _sid(request)
    text = message.strip()
    hist = HISTORY.setdefault(sid, [])
    custom_state = _custom_corpus_state_for_request(request)
    if custom_state.get("status") == "complete":
        from src.custom_corpus import answer_custom_question

        custom_answer = answer_custom_question(_custom_workspace_id(request), text, language=_lang(language))
        answer = custom_answer.get("cevap", "")
        sources = _custom_answer_sources(custom_answer)
    elif custom_state.get("status") in {"queued", "running"}:
        answer = "Le nouveau corpus est encore en cours d’indexation. Veuillez patienter quelques secondes puis réessayer."
        sources = []
    elif settings.ENABLE_APPROVED_DRIVE_CORPUS:
        answer = "Le corpus du dossier Drive approuvé n’est pas disponible. Aucune autre source ne sera utilisée."
        sources = []
    else:
        gen, sources = chat_stream(text, history=list(hist), language=_lang(language), session_id=sid)
        answer = "".join(gen)
    _remember(hist, text, answer)
    ctx = {"request": request, "message": text, "answer": render_answer(answer),
           "sources": sources, "refused": not sources}
    resp = TEMPLATES.TemplateResponse(request, "partials/chat_exchange.html", ctx)
    return _set_sid_cookie(resp, sid, request)


@app.post("/chat/stream")
def chat_stream_endpoint(request: Request, message: str = Form(...), language: str = Form("fr")) -> StreamingResponse:
    """Streams answer tokens, then a STREAM_SEP-prefixed JSON tail with the
    server-rendered answer HTML + source cards. Multi-turn via the sid cookie."""
    sid = _sid(request)
    text = message.strip()
    hist = HISTORY.setdefault(sid, [])
    custom_state = _custom_corpus_state_for_request(request)
    if custom_state.get("status") == "complete":
        from src.custom_corpus import answer_custom_question

        custom_answer = answer_custom_question(_custom_workspace_id(request), text, language=_lang(language))
        answer_text = custom_answer.get("cevap", "")
        sources = _custom_answer_sources(custom_answer)
        gen = iter([answer_text])
    elif custom_state.get("status") in {"queued", "running"}:
        answer_text = "Le nouveau corpus est encore en cours d’indexation. Veuillez patienter quelques secondes puis réessayer."
        sources = []
        gen = iter([answer_text])
    elif settings.ENABLE_APPROVED_DRIVE_CORPUS:
        sources = []
        gen = iter(["Le corpus du dossier Drive approuvé n’est pas disponible. Aucune autre source ne sera utilisée."])
    else:
        gen, sources = chat_stream(text, history=list(hist), language=_lang(language), session_id=sid)

    def produce():
        parts: list[str] = []
        for piece in gen:
            parts.append(piece)
            yield piece
        full = "".join(parts)
        _remember(hist, text, full)
        payload = {
            "answer_html": str(render_answer(full)),
            "sources_html": TEMPLATES.env.get_template("partials/_sources.html").render(sources=sources),
            "refused": not sources,
        }
        yield STREAM_SEP + json.dumps(payload)

    resp = StreamingResponse(produce(), media_type="text/plain; charset=utf-8")
    return _set_sid_cookie(resp, sid, request)


# --- Özel Korpus ------------------------------------------------------------
@app.get("/ozel-korpus", response_class=HTMLResponse)
def ozel_korpus(request: Request) -> HTMLResponse:
    sid = _sid(request)
    ctx = base_ctx(request, "ozel-korpus")
    try:
        from src.custom_corpus import summarize_custom_corpus

        ctx["summary"] = summarize_custom_corpus(_custom_workspace_id(request))
    except Exception:
        ctx["summary"] = None
    resp = TEMPLATES.TemplateResponse(request, "ozel_korpus.html", ctx)
    return _set_sid_cookie(resp, sid, request)


@app.post("/ozel-korpus/upload", response_class=HTMLResponse)
def ozel_korpus_upload(
    request: Request,
    topic_hint: str = Form(""),
    files: list[UploadFile] = File(...),
) -> HTMLResponse:
    from src.custom_corpus import start_custom_index_job

    sid = _sid(request)
    SIM_SESSIONS.pop(sid, None)
    HISTORY.pop(sid, None)
    selected = [(f.filename or "upload", f.file) for f in files if f.filename]
    try:
        job = start_custom_index_job(
            f"web_{sid}",
            selected,
            topic_hint=topic_hint,
        )
        resp = TEMPLATES.TemplateResponse(
            request,
            "partials/custom_index_status.html",
            {"request": request, "job": job},
        )
    except Exception as exc:  # noqa: BLE001 - user-facing upload failure
        resp = TEMPLATES.TemplateResponse(
            request,
            "partials/gen_error.html",
            {"request": request, "error": f"{type(exc).__name__}: {exc}"},
        )
    return _set_sid_cookie(resp, sid, request)


@app.get("/ozel-korpus/index-status", response_class=HTMLResponse)
def ozel_korpus_index_status(request: Request) -> HTMLResponse:
    from src.custom_corpus import get_custom_index_status

    status = get_custom_index_status(_custom_workspace_id(request))
    if status.get("status") == "complete" and status.get("summary"):
        return TEMPLATES.TemplateResponse(
            request,
            "partials/custom_corpus_summary.html",
            {"request": request, "summary": status["summary"]},
        )
    if status.get("status") == "error":
        return TEMPLATES.TemplateResponse(
            request,
            "partials/gen_error.html",
            {"request": request, "error": status.get("error") or status.get("message")},
        )
    return TEMPLATES.TemplateResponse(
        request,
        "partials/custom_index_status.html",
        {"request": request, "job": status},
    )


@app.post("/ozel-korpus/generate", response_class=HTMLResponse)
def ozel_korpus_generate(
    request: Request,
    material_type: str = Form("study_guide"),
    language: str = Form("fr"),
    audience: str = Form("apprenants"),
) -> HTMLResponse:
    from src.custom_corpus import (
        generate_custom_material,
        get_custom_material_prefetch_status,
        pop_ready_prefetched_material,
        start_custom_material_prefetch,
    )

    try:
        selected_type = material_type if material_type in {
            "study_guide", "process_map", "error_cards", "glossary", "simulation",
        } else "study_guide"
        selected_language = _lang(language)
        selected_audience = audience.strip() or "apprenants"
        material = pop_ready_prefetched_material(
            _custom_workspace_id(request),
            material_type=selected_type,
            language=selected_language,
            audience=selected_audience,
            wait_s=CUSTOM_MATERIAL_PREFETCH_WAIT_S if selected_type == "simulation" else 0.0,
        )
        served_prefetch = material is not None
        if material is None:
            if selected_type == "simulation":
                prefetch = start_custom_material_prefetch(
                    _custom_workspace_id(request),
                    material_type=selected_type,
                    language=selected_language,
                    audience=selected_audience,
                )
                if prefetch.get("status") in {"queued", "running"}:
                    return TEMPLATES.TemplateResponse(
                        request,
                        "partials/custom_material_pending.html",
                        {
                            "request": request,
                            "material_type": selected_type,
                            "language": selected_language,
                            "audience": selected_audience,
                            "status": get_custom_material_prefetch_status(
                                _custom_workspace_id(request),
                                material_type=selected_type,
                                language=selected_language,
                                audience=selected_audience,
                            ),
                        },
                    )
            material = generate_custom_material(
                _custom_workspace_id(request),
                material_type=selected_type,
                language=selected_language,
                audience=selected_audience,
            )
        elif selected_type == "simulation":
            start_custom_material_prefetch(
                _custom_workspace_id(request),
                material_type=selected_type,
                language=selected_language,
                audience=selected_audience,
            )
        material["_served_from_prefetch"] = served_prefetch
        if "hata" in material:
            return TEMPLATES.TemplateResponse(
                request,
                "partials/gen_error.html",
                {"request": request, "error": material.get("hata", "Bilinmeyen hata")},
            )
        return TEMPLATES.TemplateResponse(
            request,
            "partials/custom_material.html",
            {"request": request, "d": material},
        )
    except Exception as exc:  # noqa: BLE001 - user-facing generation failure
        return TEMPLATES.TemplateResponse(
            request,
            "partials/gen_error.html",
            {"request": request, "error": f"{type(exc).__name__}: {exc}"},
        )


@app.get("/ozel-korpus/material-status", response_class=HTMLResponse)
def ozel_korpus_material_status(
    request: Request,
    material_type: str = "simulation",
    language: str = "fr",
    audience: str = "apprenants",
) -> HTMLResponse:
    from src.custom_corpus import (
        get_custom_material_prefetch_status,
        pop_ready_prefetched_material,
        start_custom_material_prefetch,
    )

    selected_type = material_type if material_type in {
        "study_guide", "process_map", "error_cards", "glossary", "simulation",
    } else "simulation"
    selected_language = _lang(language)
    selected_audience = audience.strip() or "apprenants"
    material = pop_ready_prefetched_material(
        _custom_workspace_id(request),
        material_type=selected_type,
        language=selected_language,
        audience=selected_audience,
        wait_s=0.1,
    )
    if material is not None:
        if "hata" in material:
            return TEMPLATES.TemplateResponse(
                request,
                "partials/gen_error.html",
                {"request": request, "error": material.get("hata", "Bilinmeyen hata")},
            )
        material["_served_from_prefetch"] = True
        if selected_type == "simulation":
            start_custom_material_prefetch(
                _custom_workspace_id(request),
                material_type=selected_type,
                language=selected_language,
                audience=selected_audience,
            )
        return TEMPLATES.TemplateResponse(
            request,
            "partials/custom_material.html",
            {"request": request, "d": material},
        )

    status = get_custom_material_prefetch_status(
        _custom_workspace_id(request),
        material_type=selected_type,
        language=selected_language,
        audience=selected_audience,
    )
    if status.get("status") == "error":
        return TEMPLATES.TemplateResponse(
            request,
            "partials/gen_error.html",
            {"request": request, "error": status.get("error") or status.get("message")},
        )
    return TEMPLATES.TemplateResponse(
        request,
        "partials/custom_material_pending.html",
        {
            "request": request,
            "material_type": selected_type,
            "language": selected_language,
            "audience": selected_audience,
            "status": status,
        },
    )


@app.post("/ozel-korpus/ask", response_class=HTMLResponse)
def ozel_korpus_ask(
    request: Request,
    question: str = Form(...),
    language: str = Form("fr"),
) -> HTMLResponse:
    from src.custom_corpus import answer_custom_question

    try:
        answer = answer_custom_question(
            _custom_workspace_id(request),
            question,
            language=_lang(language),
        )
        if "hata" in answer:
            return TEMPLATES.TemplateResponse(
                request,
                "partials/gen_error.html",
                {"request": request, "error": answer.get("hata", "Bilinmeyen hata")},
            )
        return TEMPLATES.TemplateResponse(
            request,
            "partials/custom_answer.html",
            {"request": request, "d": answer},
        )
    except Exception as exc:  # noqa: BLE001 - user-facing custom Q&A failure
        return TEMPLATES.TemplateResponse(
            request,
            "partials/gen_error.html",
            {"request": request, "error": f"{type(exc).__name__}: {exc}"},
        )


def _generate(request: Request, partial: str, fn, **kwargs) -> HTMLResponse:
    try:
        data = fn(**kwargs)
        return TEMPLATES.TemplateResponse(request, partial, {"request": request, "d": data})
    except Exception as exc:  # noqa: BLE001 — surface generation failures in the UI
        return TEMPLATES.TemplateResponse(
            request, "partials/gen_error.html",
            {"request": request, "error": f"{type(exc).__name__}: {exc}"},
        )


@app.get("/ozel-korpus/sources")
def approved_sources() -> JSONResponse:
    if not settings.ENABLE_APPROVED_DRIVE_CORPUS:
        return JSONResponse({"error": "Approved Drive corpus mode is disabled."}, status_code=404)
    from src.approved_corpus import load_index

    try:
        index = load_index()
        return JSONResponse({
            "source_folder_id": index["source_folder_id"],
            "source_url": index["source_url"],
            "documents": index["documents"],
            "skipped": index.get("skipped", []),
            "vector_count": index["vector_index"]["vector_count"],
        })
    except Exception:
        return JSONResponse({"error": "The approved corpus is unavailable."}, status_code=503)


def _custom_workspace_id(request: Request) -> str:
    if settings.ENABLE_APPROVED_DRIVE_CORPUS:
        from src.approved_corpus import WORKSPACE_ID
        from src.custom_corpus import get_custom_index_status

        sid = request.cookies.get("sid")
        if sid and _SID_RE.fullmatch(sid):
            personal = f"web_{sid}"
            state = get_custom_index_status(personal)
            if state.get("status") in {"queued", "running", "complete", "error"}:
                return personal
        return WORKSPACE_ID
    return f"web_{_sid(request)}"


@app.post("/ozel-korpus/use-default", response_class=HTMLResponse)
def use_default_corpus(request: Request) -> HTMLResponse:
    if not settings.ENABLE_APPROVED_DRIVE_CORPUS:
        return HTMLResponse("Default Drive corpus is disabled.", status_code=404)
    old_sid = request.cookies.get("sid")
    if old_sid and _SID_RE.fullmatch(old_sid):
        HISTORY.pop(old_sid, None)
        SIM_SESSIONS.pop(old_sid, None)
    # Start a fresh selection without deleting the uploaded documents.
    response = RedirectResponse("/ozel-korpus", status_code=303)
    return _set_sid_cookie(response, uuid.uuid4().hex, request)


def _custom_corpus_state_for_request(request: Request) -> dict:
    try:
        from src.custom_corpus import get_custom_index_status

        return get_custom_index_status(_custom_workspace_id(request))
    except Exception:
        return {"status": "idle", "summary": None, "error": None}


def _custom_answer_sources(answer: dict) -> list[dict]:
    files = answer.get("ilgili_dosyalar") or ["corpus personnalisé"]
    refs = answer.get("kaynak_referanslari") or []
    sources = []
    for idx, filename in enumerate(files):
        sources.append(
            {
                "filename": filename,
                "score": None,
                "snippet": ", ".join(refs) if idx == 0 and refs else "",
            }
        )
    return sources


def _strip_private_generation_fields(data: dict) -> dict:
    clean = dict(data)
    clean.pop("_confidence_source_chunks", None)
    clean.pop("_confidence_content_type", None)
    return clean


def _generate_fast_simulation(language: str) -> dict:
    from src.generators import generate_simulation_scenario

    return _strip_private_generation_fields(
        generate_simulation_scenario(
            language=_lang(language),
            defer_confidence=True,
            top_k=5,
        )
    )


@lru_cache(maxsize=1)
def _load_sim_seed_pool() -> dict:
    if not SIM_POOL_PATH.exists():
        return {"tr": [], "fr": []}
    try:
        data = json.loads(SIM_POOL_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {"tr": [], "fr": []}
    return {
        "tr": list(data.get("tr") or []),
        "fr": list(data.get("fr") or []),
    }


def _get_seed_simulation(language: str, exclude_signatures: set[str] | None = None) -> dict | None:
    lang = _lang(language)
    pool = _load_sim_seed_pool().get(lang) or []
    if not pool:
        return None
    exclude_signatures = exclude_signatures or set()
    start = _SIM_POOL_CURSOR.get(lang, 0) % len(pool)
    for offset in range(len(pool)):
        idx = (start + offset) % len(pool)
        candidate = deepcopy(pool[idx])
        candidate.setdefault("_confidence_status", "pool_pending")
        candidate.setdefault("validation_status", "generated_pending_expert")
        if _scenario_signature(candidate) in exclude_signatures:
            continue
        _SIM_POOL_CURSOR[lang] = (idx + 1) % len(pool)
        return candidate
    return None


def _seed_pool_has_candidate(language: str, exclude_signatures: set[str] | None = None) -> bool:
    lang = _lang(language)
    exclude_signatures = exclude_signatures or set()
    for scenario in _load_sim_seed_pool().get(lang) or []:
        if _scenario_signature(scenario) not in exclude_signatures:
            return True
    return False


def _prune_sim_cache(language: str, now: float | None = None) -> None:
    now = now or time.time()
    bucket = _SIM_CACHE.setdefault(language, deque())
    while bucket and (now - bucket[0][0]) > SIM_PREFETCH_TTL_S:
        bucket.popleft()
    while len(bucket) > SIM_CACHE_MAX:
        bucket.popleft()


def _sim_prefetch_done(language: str, future: Future) -> None:
    try:
        result = future.result()
    except Exception:
        with _SIM_LOCK:
            if _SIM_FUTURES.get(language) is future:
                _SIM_FUTURES[language] = None
        return
    with _SIM_LOCK:
        if _SIM_FUTURES.get(language) is future:
            _SIM_FUTURES[language] = None
        future._sim_cb_ran = True  # type: ignore[attr-defined]
        if future in _SIM_CLAIMED:
            _SIM_CLAIMED.discard(future)
            return
        if isinstance(result, dict) and "hata" not in result:
            bucket = _SIM_CACHE.setdefault(language, deque())
            bucket.append((time.time(), result))
            _prune_sim_cache(language)


def _ensure_sim_prefetch(language: str) -> None:
    lang = _lang(language)
    with _SIM_LOCK:
        _prune_sim_cache(lang)
        if len(_SIM_CACHE.setdefault(lang, deque())) >= SIM_CACHE_MAX:
            return
        future = _SIM_FUTURES.get(lang)
        if future is not None and not future.done():
            return
        future = _SIM_EXECUTOR.submit(_generate_fast_simulation, lang)
        _SIM_FUTURES[lang] = future
    # Register outside _SIM_LOCK: an already-finished future runs the callback
    # synchronously in this thread, and the callback takes _SIM_LOCK (non-reentrant).
    future.add_done_callback(lambda fut, l=lang: _sim_prefetch_done(l, fut))


def _maybe_ensure_sim_prefetch(language: str, exclude_signatures: set[str] | None = None) -> None:
    if settings.ENABLE_APPROVED_DRIVE_CORPUS:
        return
    if _seed_pool_has_candidate(language, exclude_signatures):
        return
    _ensure_sim_prefetch(language)


def _get_or_generate_simulation(
    language: str,
    exclude_signatures: set[str] | None = None,
) -> dict:
    lang = _lang(language)
    cached_result: dict | None = None
    new_future: Future | None = None
    with _SIM_LOCK:
        _prune_sim_cache(lang)
        bucket = _SIM_CACHE.setdefault(lang, deque())
        while bucket:
            _, candidate = bucket.popleft()
            if exclude_signatures and _scenario_signature(candidate) in exclude_signatures:
                continue
            cached_result = candidate
            break
        if cached_result is not None:
            future = None
        else:
            seed = _get_seed_simulation(lang, exclude_signatures)
            if seed is not None:
                cached_result = seed
                future = None
            else:
                future = _SIM_FUTURES.get(lang)
                if future is None or future.done():
                    future = _SIM_EXECUTOR.submit(_generate_fast_simulation, lang)
                    _SIM_FUTURES[lang] = future
                    new_future = future

    if new_future is not None:
        # Outside _SIM_LOCK (see _ensure_sim_prefetch).
        new_future.add_done_callback(lambda fut, l=lang: _sim_prefetch_done(l, fut))

    if cached_result is not None:
        _maybe_ensure_sim_prefetch(lang, exclude_signatures)
        return cached_result

    assert future is not None
    try:
        result = future.result(timeout=SIM_POST_WAIT_S)
    except Exception as exc:
        return {"hata": str(exc), "ham_cikti": ""}

    with _SIM_LOCK:
        if _SIM_FUTURES.get(lang) is future:
            _SIM_FUTURES[lang] = None
        bucket = _SIM_CACHE.setdefault(lang, deque())
        for idx, (_, cached) in enumerate(list(bucket)):
            if cached is result:
                del bucket[idx]
                break
        else:
            # Callback has not run yet: tell it not to cache what we return.
            if not getattr(future, "_sim_cb_ran", False):
                _SIM_CLAIMED.add(future)
    _maybe_ensure_sim_prefetch(lang, exclude_signatures)
    return result


def _custom_corpus_summary_for_request(request: Request) -> dict | None:
    state = _custom_corpus_state_for_request(request)
    if state.get("status") == "complete":
        return state.get("summary")
    return None


def _custom_corpus_pending_response(request: Request) -> HTMLResponse:
    return TEMPLATES.TemplateResponse(
        request,
        "partials/gen_error.html",
        {
            "request": request,
            "error": "Le nouveau corpus est encore en cours d’indexation. Veuillez patienter quelques secondes puis réessayer.",
        },
    )


def _approved_corpus_unavailable(request: Request) -> HTMLResponse:
    return TEMPLATES.TemplateResponse(
        request, "partials/gen_error.html",
        {"request": request, "error": "Le corpus du dossier Drive approuvé n’est pas disponible. Aucune autre source ne sera utilisée."},
        status_code=503,
    )


def _custom_material_or_none(
    request: Request,
    *,
    material_type: str,
    language: str,
    audience: str = "apprenants",
) -> HTMLResponse | None:
    state = _custom_corpus_state_for_request(request)
    if state.get("status") in {"queued", "running"}:
        return _custom_corpus_pending_response(request)
    if state.get("status") != "complete":
        if settings.ENABLE_APPROVED_DRIVE_CORPUS:
            return _approved_corpus_unavailable(request)
        return None

    from src.custom_corpus import generate_custom_material

    material = generate_custom_material(
        _custom_workspace_id(request),
        material_type=material_type if material_type in {
            "study_guide", "process_map", "error_cards", "glossary", "simulation",
        } else "study_guide",
        language=_lang(language),
        audience=audience,
    )
    if "hata" in material:
        return TEMPLATES.TemplateResponse(
            request,
            "partials/gen_error.html",
            {"request": request, "error": material.get("hata", "Bilinmeyen hata")},
        )
    return TEMPLATES.TemplateResponse(
        request,
        "partials/custom_material.html",
        {"request": request, "d": material},
    )


def _custom_simulation_question(
    workspace_id: str,
    *,
    language: str,
    audience: str = "apprenants",
    previous_questions: list[dict] | None = None,
    focus_topics: list[str] | None = None,
) -> dict:
    from src.custom_corpus import generate_custom_material, generate_custom_simulation, get_custom_source_evidence, pop_ready_prefetched_material

    material = None if (previous_questions or focus_topics) else pop_ready_prefetched_material(
        workspace_id,
        material_type="simulation",
        language=_lang(language),
        audience=audience,
        wait_s=CUSTOM_MATERIAL_PREFETCH_WAIT_S,
    )
    if previous_questions or focus_topics:
        material = generate_custom_simulation(
            workspace_id, language=_lang(language), audience=audience,
            focus_topics=focus_topics,
            previous_questions=[{"title": q.get("senaryo_basligi", ""), "question": q.get("soru", ""),
                                 "sources": list(q.get("kaynak_chunk_indeksleri") or [])}
                                for q in (previous_questions or [])[-15:]],
        )
    elif material is None:
        # No prefetched first question: vary the focus per session, otherwise every learner's
        # first question comes from the same deterministic retrieval and looks identical.
        material = generate_custom_simulation(
            workspace_id, language=_lang(language), audience=audience,
            variation=random.randrange(5),
        )
    if material.get("hata"):
        return material
    question = _custom_sim_to_session_question(material)
    try:
        evidence = get_custom_source_evidence(workspace_id, question["kaynak_chunk_indeksleri"])
    except Exception:  # noqa: BLE001 - a corpus read failure must not surface as a 500
        logging.getLogger(__name__).exception("Source evidence lookup failed")
        evidence = []
    if not evidence:
        return {"hata": "Les passages sources de cette question sont indisponibles. Veuillez réessayer."}
    question["source_documents"] = evidence
    return question


def _custom_sim_to_session_question(material: dict) -> dict:
    options = []
    for option in material.get("secenekler") or []:
        if not isinstance(option, dict):
            continue
        options.append(
            {
                "id": str(option.get("id", "")).strip() or chr(97 + len(options)),
                "metin": option.get("metin", ""),
                "dogru_mu": bool(option.get("dogru_mu")),
                "geri_bildirim": option.get("geri_bildirim", ""),
                "sonuc": option.get("tuzak_aciklamasi") or option.get("geri_bildirim", ""),
            }
        )
    return {
        "senaryo_basligi": material.get("senaryo_basligi") or material.get("konu") or "Simulation",
        "durum_aciklamasi": material.get("durum") or "",
        "soru": material.get("soru") or "",
        "secenekler": options,
        "ogrenme_hedefi": material.get("ogrenme_hedefi") or "",
        "kaynak_chunk_indeksleri": list(material.get("kaynak_referanslari") or []),
        "_confidence_status": "custom_corpus",
        "difficulty": material.get("difficulty") if material.get("difficulty") in {"basic", "intermediate", "advanced"} else None,
        "validation_status": material.get("topic_status", "generated_pending_expert"),
    }


def _scenario_signature(scenario: dict) -> str:
    title = str(scenario.get("senaryo_basligi") or "").lower()
    objective = str(scenario.get("ogrenme_hedefi") or "").lower()
    sources = "|".join(str(s) for s in scenario.get("kaynak_chunk_indeksleri") or [])
    text = re.sub(r"[^a-z0-9çğıöşüâêîôûéèàùœ -]+", " ", f"{title} {objective}")
    words = [w for w in text.split() if len(w) > 3]
    return " ".join(words[:8]) + "|" + sources


def _new_sim_session(
    language: str,
    first: dict,
    *,
    source: str = "official",
    custom_workspace_id: str | None = None,
    question_count: int = SIM_SESSION_SIZE,
) -> dict:
    return {
        "id": uuid.uuid4().hex[:12],
        "language": _lang(language),
        "source": source,
        "custom_workspace_id": custom_workspace_id,
        "target_count": question_count,
        "current_index": 0,
        "questions": [first],
        "answers": [],
        "started_at": time.time(),
        "completed_at": None,
    }


def _current_sim_question(session: dict) -> dict | None:
    idx = int(session.get("current_index", 0))
    questions = session.get("questions") or []
    if 0 <= idx < len(questions):
        return questions[idx]
    return None


def _sim_score(session: dict) -> int:
    return sum(1 for a in session.get("answers", []) if a.get("correct"))


def _sim_answer_count(session: dict) -> int:
    return len(session.get("answers", []))


def _is_sim_complete(session: dict) -> bool:
    return _sim_answer_count(session) >= int(session.get("target_count", SIM_SESSION_SIZE))


def _refill_sim_session(session: dict) -> None:
    """Best-effort: make sure the current/next question slot exists."""
    if _is_sim_complete(session):
        return
    target_ready = min(
        int(session.get("target_count", SIM_SESSION_SIZE)),
        int(session.get("current_index", 0)) + 2,
    )
    signatures = {_scenario_signature(q) for q in session.get("questions", [])}
    duplicate_attempts = 0
    while len(session.get("questions", [])) < target_ready:
        is_custom = session.get("source") == "custom_corpus" and session.get("custom_workspace_id")
        if is_custom:
            candidate = _custom_simulation_question(
                str(session["custom_workspace_id"]),
                language=session.get("language", "fr"),
                previous_questions=session.get("questions", []),
                focus_topics=session.get("focus_topics"),
            )
        else:
            candidate = _get_or_generate_simulation(
                session.get("language", "fr"),
                exclude_signatures=signatures,
            )
        if "hata" in candidate:
            break
        sig = _scenario_signature(candidate)
        if sig in signatures and len(signatures) >= 1 and not (is_custom and settings.MOCK_MODE):
            if is_custom and duplicate_attempts < 2:
                duplicate_attempts += 1
                continue
            _maybe_ensure_sim_prefetch(session.get("language", "fr"), signatures)
            break
        session["questions"].append(candidate)
        signatures.add(sig)


def _render_sim_session(request: Request, session: dict, *, answered: dict | None = None) -> HTMLResponse:
    if _is_sim_complete(session):
        session["completed_at"] = session.get("completed_at") or time.time()
        return TEMPLATES.TemplateResponse(
            request,
            "partials/simulation_summary.html",
            {
                "request": request,
                "session": session,
                "score": _sim_score(session),
                "weak_topics": _sim_weak_topics(session),
            },
        )

    question = _current_sim_question(session)
    if question is None:
        _refill_sim_session(session)
        question = _current_sim_question(session)
    if question is None:
        return TEMPLATES.TemplateResponse(
            request,
            "partials/gen_error.html",
            {"request": request, "error": "Simülasyon sorusu hazırlanamadı."},
        )

    if (
        session.get("source") != "custom_corpus"
        and len(session.get("questions", [])) < int(session.get("target_count", SIM_SESSION_SIZE))
    ):
        signatures = {_scenario_signature(q) for q in session.get("questions", [])}
        _maybe_ensure_sim_prefetch(session.get("language", "fr"), signatures)
    return TEMPLATES.TemplateResponse(
        request,
        "partials/simulation_session.html",
        {
            "request": request,
            "session": session,
            "d": question,
            "answered": answered,
            "score": _sim_score(session),
            "answered_count": _sim_answer_count(session),
        },
    )


def _find_option(question: dict, option_id: str) -> dict | None:
    wanted = str(option_id).strip().lower()
    for option in question.get("secenekler") or []:
        if str(option.get("id")).strip().lower() == wanted:
            return option
    return None


def _correct_option(question: dict) -> dict | None:
    for option in question.get("secenekler") or []:
        if option.get("dogru_mu"):
            return option
    return None


def _option_display_label(question: dict, option_id: str) -> str:
    for position, option in enumerate(question.get("secenekler") or []):
        if str(option.get("id", "")).casefold() == str(option_id).casefold():
            return chr(65 + position)
    return ""


def _sim_weak_topics(session: dict) -> list[str]:
    topics: list[str] = []
    for answer in session.get("answers", []):
        if answer.get("correct"):
            continue
        objective = str(answer.get("learning_objective") or "").strip()
        title = str(answer.get("title") or "").strip()
        topic = objective or title
        if topic and topic not in topics:
            topics.append(topic)
    return topics[:5]


# --- Süreç Haritası & Hata Kartları ---------------------------------------
@app.get("/surec", response_class=HTMLResponse)
def surec(request: Request) -> HTMLResponse:
    ctx = base_ctx(request, "surec")
    ctx["custom_summary"] = _custom_corpus_summary_for_request(request)
    return TEMPLATES.TemplateResponse(request, "surec.html", ctx)


@app.post("/surec/process-map", response_class=HTMLResponse)
def surec_process_map(request: Request, language: str = Form("fr")) -> HTMLResponse:
    custom = _custom_material_or_none(request, material_type="process_map", language=language)
    if custom is not None:
        return custom
    from src.generators import generate_process_map
    return _generate(request, "partials/process_map.html", generate_process_map, language=_lang(language))


@app.post("/surec/error-cards", response_class=HTMLResponse)
def surec_error_cards(request: Request, language: str = Form("fr")) -> HTMLResponse:
    custom = _custom_material_or_none(request, material_type="error_cards", language=language)
    if custom is not None:
        return custom
    from src.generators import generate_error_cards
    return _generate(request, "partials/error_cards.html", generate_error_cards, language=_lang(language))


@app.post("/surec/glossary", response_class=HTMLResponse)
def surec_glossary(request: Request, language: str = Form("fr")) -> HTMLResponse:
    custom = _custom_material_or_none(request, material_type="glossary", language=language)
    if custom is not None:
        return custom
    from src.generators import generate_glossary
    return _generate(request, "partials/glossary.html", generate_glossary, language=_lang(language))


# --- İnteraktif Simülasyon -------------------------------------------------
@app.get("/simulasyon", response_class=HTMLResponse)
def simulasyon(request: Request) -> HTMLResponse:
    sid = _sid(request)
    ctx = base_ctx(request, "simulasyon")
    ctx["session"] = SIM_SESSIONS.get(sid)
    ctx["custom_summary"] = _custom_corpus_summary_for_request(request)
    resp = TEMPLATES.TemplateResponse(request, "simulasyon.html", ctx)
    return _set_sid_cookie(resp, sid, request)


@app.post("/simulasyon", response_class=HTMLResponse)
def simulasyon_generate(request: Request, language: str = Form("fr"), question_count: int = Form(SIM_SESSION_SIZE)) -> HTMLResponse:
    return simulasyon_start(request, language, question_count)


@app.post("/simulasyon/start", response_class=HTMLResponse)
def simulasyon_start(request: Request, language: str = Form("fr"), question_count: int = Form(SIM_SESSION_SIZE)) -> HTMLResponse:
    if question_count not in SIM_SESSION_LENGTHS:
        return HTMLResponse("Choisissez une session de 5, 10 ou 15 questions.", status_code=422)
    sid = _sid(request)
    lang = _lang(language)
    custom_summary = _custom_corpus_summary_for_request(request)
    custom_workspace_id = _custom_workspace_id(request) if custom_summary else None
    if custom_workspace_id:
        data = _custom_simulation_question(custom_workspace_id, language=lang)
    elif settings.ENABLE_APPROVED_DRIVE_CORPUS:
        return _approved_corpus_unavailable(request)
    else:
        data = _get_or_generate_simulation(lang)
    if "hata" in data:
        return TEMPLATES.TemplateResponse(
            request, "partials/gen_error.html",
            {"request": request, "error": data.get("hata", "Bilinmeyen hata")},
        )
    session = _new_sim_session(
        lang,
        data,
        source="custom_corpus" if custom_workspace_id else "official",
        custom_workspace_id=custom_workspace_id,
        question_count=question_count,
    )
    _evict_sim_sessions()
    SIM_SESSIONS[sid] = session
    resp = _render_sim_session(request, session)
    return _set_sid_cookie(resp, sid, request)


@app.post("/simulasyon/practice-weak", response_class=HTMLResponse)
def simulasyon_practice_weak(request: Request, question_count: int = Form(SIM_SESSION_SIZE)) -> HTMLResponse:
    """Start a remedial session targeting the topics the learner just got wrong."""
    if question_count not in SIM_SESSION_LENGTHS:
        return HTMLResponse("Choisissez une session de 5, 10 ou 15 questions.", status_code=422)
    sid = _sid(request)
    previous = SIM_SESSIONS.get(sid)
    # Topics come from the server-side session, never from the request body.
    topics = _sim_weak_topics(previous) if previous and _is_sim_complete(previous) else []
    workspace_id = previous.get("custom_workspace_id") if previous else None
    if not topics or previous.get("source") != "custom_corpus" or not workspace_id:
        return TEMPLATES.TemplateResponse(
            request, "partials/gen_error.html",
            {"request": request, "error": "Aucun point faible à retravailler pour cette session."},
            status_code=409,
        )
    lang = previous.get("language", "fr")
    data = _custom_simulation_question(str(workspace_id), language=lang, focus_topics=topics)
    if "hata" in data:
        return TEMPLATES.TemplateResponse(
            request, "partials/gen_error.html",
            {"request": request, "error": data.get("hata", "Bilinmeyen hata")},
        )
    session = _new_sim_session(
        lang, data, source="custom_corpus", custom_workspace_id=str(workspace_id),
        question_count=question_count,
    )
    session["focus_topics"] = topics
    _evict_sim_sessions()
    SIM_SESSIONS[sid] = session
    return _set_sid_cookie(_render_sim_session(request, session), sid, request)


@app.post("/simulasyon/answer", response_class=HTMLResponse)
def simulasyon_answer(
    request: Request,
    option_id: str = Form(..., max_length=64),
) -> HTMLResponse:
    sid = _sid(request)
    session = SIM_SESSIONS.get(sid)
    if not session:
        return simulasyon_start(request, "fr", SIM_SESSION_SIZE)

    question = _current_sim_question(session)
    if question is None:
        return _render_sim_session(request, session)

    selected = _find_option(question, option_id)
    correct = _correct_option(question)
    if selected is None:
        return _render_sim_session(request, session)

    answered = {
        "selected_id": option_id,
        "correct": bool(selected.get("dogru_mu")),
        "selected": selected,
        "correct_option": correct,
    }
    if len(session.get("answers", [])) == int(session.get("current_index", 0)):
        session.setdefault("answers", []).append(
            {
                "question_index": int(session.get("current_index", 0)),
                "title": question.get("senaryo_basligi"),
                "selected_id": option_id,
                "selected_label": _option_display_label(question, option_id),
                "selected_text": selected.get("metin"),
                "correct": answered["correct"],
                "correct_id": correct.get("id") if correct else None,
                "correct_label": _option_display_label(question, correct.get("id")) if correct else "",
                "correct_text": correct.get("metin") if correct else None,
                "feedback": selected.get("geri_bildirim"),
                "result": selected.get("sonuc"),
                "learning_objective": question.get("ogrenme_hedefi"),
                "sources": list(question.get("kaynak_chunk_indeksleri") or []),
                "source_documents": question.get("source_documents") or [],
            }
        )

    if not _is_sim_complete(session):
        signatures = {_scenario_signature(q) for q in session.get("questions", [])}
        _maybe_ensure_sim_prefetch(session.get("language", "fr"), signatures)
    return _render_sim_session(request, session, answered=answered)


@app.post("/simulasyon/current", response_class=HTMLResponse)
def simulasyon_current(request: Request) -> HTMLResponse:
    sid = _sid(request)
    session = SIM_SESSIONS.get(sid)
    if not session:
        return simulasyon_start(request, "fr", SIM_SESSION_SIZE)
    return _render_sim_session(request, session)


@app.post("/simulasyon/next", response_class=HTMLResponse)
def simulasyon_next(request: Request) -> HTMLResponse:
    sid = _sid(request)
    session = SIM_SESSIONS.get(sid)
    if not session:
        return simulasyon_start(request, "fr", SIM_SESSION_SIZE)

    # B1: only advance once the current question has been answered, otherwise
    # /answer (which requires len(answers)==current_index) would drop answers forever.
    if (
        not _is_sim_complete(session)
        and _sim_answer_count(session) > int(session.get("current_index", 0))
    ):
        session["current_index"] = min(
            int(session.get("current_index", 0)) + 1,
            int(session.get("target_count", SIM_SESSION_SIZE)) - 1,
        )
        _refill_sim_session(session)
    return _render_sim_session(request, session)


@app.post("/simulasyon/reset", response_class=HTMLResponse)
def simulasyon_reset(request: Request, language: str = Form("fr"), question_count: int = Form(SIM_SESSION_SIZE)) -> HTMLResponse:
    sid = _sid(request)
    SIM_SESSIONS.pop(sid, None)
    return simulasyon_start(request, language, question_count)


# --- Uzman Onay Paneli (light governance review) --------------------------
@app.get("/onay", response_class=HTMLResponse)
def onay(request: Request) -> HTMLResponse:
    return TEMPLATES.TemplateResponse(request, "onay.html", base_ctx(request, "onay"))


@app.post("/onay/review", response_class=HTMLResponse)
def onay_review(request: Request, language: str = Form("fr")) -> HTMLResponse:
    if settings.ENABLE_APPROVED_DRIVE_CORPUS:
        return _custom_material_or_none(request, material_type="error_cards", language=language)
    from src.generators import generate_error_cards
    return _generate(request, "partials/approval_queue.html", generate_error_cards, language=_lang(language))


@app.get("/{slug}", response_class=HTMLResponse)
def stub(request: Request, slug: str) -> HTMLResponse:
    if slug not in STUBS:
        return HTMLResponse("Sayfa bulunamadı", status_code=404)
    heading, subheading = STUBS[slug]
    ctx = base_ctx(request, slug)
    ctx.update({"heading": heading, "subheading": subheading})
    return TEMPLATES.TemplateResponse(request, "stub.html", ctx)
