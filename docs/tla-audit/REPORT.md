# State Machine & TLA+ Audit — tee-model-poc

**TLC status:** NOT run. `java` is a stub (no JRE) and `tla2tools.jar` is not installed. All counterexamples below are hand-derived by symbolic exploration and are **unverified by TLC**. Run: `java -cp tla2tools.jar tlc2.TLC -config X.cfg X.tla`. Scope was a focused read of `src/job_queue.py`, `src/custom_corpus.py` (L316–800) and `web/main.py` (sim/session code); retrieval, chatbot, persistence, rate-limit and the Streamlit `app.py` were not audited.

## 1. Executive Summary
- State machines found: **4 explicit** (status strings) + **3 implicit** = 7.
- Findings: 3 invariant violations (1 stuck-state, 1 cursor desync, 1 on-disk inconsistency) + 3 lower-severity issues. None checked by TLC.
- **Status: B1–B6 fixed in code (targeted tests in `tests/test_custom_corpus.py`, `tests/test_web_frontend.py`, `tests/test_llm_retry.py`: 29 passing; fixes not re-verified with TLC; full suite not run).**

## 2. Inventory
| Entity | Type | Files | State vars | Risk |
|:--|:--|:--|:--|:--|
| Generic job queue | Explicit | src/job_queue.py | `status` queued/running/done/error | Low |
| Custom-corpus index job | Explicit | src/custom_corpus.py:520-640 | `_INDEX_JOBS[ws].status` queued/running/complete/error, `job_id`, `future` | **High** |
| Material prefetch | Explicit | src/custom_corpus.py:650-790 | `_MATERIAL_PREFETCH[key].status`, key incl. index mtime | Medium |
| Simulation session | Implicit | web/main.py:781-925, 977-1080 | `current_index`, `answers[]`, `questions[]`, `completed_at` | **High** |
| Sim prefetch cache | Implicit | web/main.py:570-665 | `_SIM_CACHE` deque, `_SIM_FUTURES`, seed cursor | Medium |
| On-disk custom index | Implicit | custom_corpus.py (`index.json` + vector store) | two files whose versions must match | **High** |
| Pending uploads dir | Implicit | custom_corpus.py:124,502,617 | exists/removed | Low |

## 3. Bugs
**B1 — Simulation session stuck (Invalid Transition). [FIXED]** `/simulasyon/next` (main.py ~L1060) advances `current_index` without checking the current question was answered; `/answer` only records when `len(answers)==current_index` (~L1023). Trace: start (idx=0, answers=0) → POST /next (idx=1) → POST /answer: `0 != 1`, answer silently dropped, UI shows feedback → never reaches `answers==5`, summary unreachable. Also reachable by double-click on "Sonraki Soru" (two concurrent /next, no lock on `SIM_SESSIONS`). Violates `Aligned == idx <= answers` (SimSession.tla). Fix: in `/next`, require `len(answers) > current_index`; hold a per-session lock; make /answer record by `question_index` rather than count equality.

**B2 — Stale job overwrites newer job's status (Race, Flag Desync). [FIXED]** `_run_custom_index_job` sets `status="running"` on `_INDEX_JOBS[ws]` without checking `job_id` (L570-575), while completion is guarded. With `CUSTOM_BACKGROUND_WORKERS = 2`: upload A (j1), upload B (j2) replaces the record; worker 2 runs j2 to `complete`/`error`; worker 1 then starts j1 and flips the record back to `running`; j1's finish is ignored (job_id mismatch) → status stuck `running`, UI polls forever. Violates `NotStuck` (IndexJobs.tla, GuardStart=FALSE). Fix: guard with `job.get("job_id") == job_id`; also serialize jobs per workspace.

**B3 — Index/vector inconsistency from concurrent index jobs. [FIXED]** Same two jobs both run `_reset_vector_index` / `_write_vector_index` / write `index.json` for one workspace (separate `version_id`s, no per-workspace lock). Interleaving: j1.reset, j2.reset, j1.vec, j2.vec, j2.idx, j1.idx → index.json from j1, vectors from j2. Violates `Consistent` (unverified: depends on whether vector writes are isolated by `version_id`; if they are, impact is reduced to stale-index-wins). Fix: per-workspace lock or reject upload while a job is queued/running; write to a temp dir and atomically rename.

**Applied (B1–B3):**
- B1: `/simulasyon/next` (web/main.py) advances only if `len(answers) > current_index`. Residual: two truly concurrent /next requests can still both advance; a per-session lock is still recommended.
- B2: `_run_custom_index_job` (src/custom_corpus.py) marks `running` only if `job_id` matches the stored record.
- B3: `start_custom_index_job` raises `ValueError` if a job is queued/running for the workspace (checked before saving and again atomically at registration), and `save_uploaded_documents` holds a per-workspace lock for the whole write. A regression test covers rejection while a job is active; the concurrent race itself is untested. The temp-dir + atomic-rename suggestion is not implemented.

**B4 (Medium) — Sim cache duplicate serve. [FIXED]** `_get_or_generate_simulation` waits on `future.result()` then removes the result from the cache by identity, but `_sim_prefetch_done` (the future's done-callback) can append it *after* that removal runs, so the same scenario is returned to the caller and also cached for the next session.

**Applied (B4):** `_get_or_generate_simulation` now marks the future as claimed (`_SIM_CLAIMED`, under `_SIM_LOCK`) when it returns the result itself and the done-callback has not yet run; `_sim_prefetch_done` skips caching claimed futures. Both callback orderings are handled. The regression test is timing-dependent, so it may exercise only one ordering on a given run.

**B5 (Low) — complete→error regression. [FIXED]** In `_run_custom_index_job` the post-`complete` `start_custom_material_prefetch` call is inside the same `try`; an exception there overwrites a completed job with `error`. Move it out of the try.

**B6 (Low) — Unbounded growth / lost jobs. [FIXED except persistence]** `SIM_SESSIONS` and `job_queue._jobs` are never evicted; `wait_for_job(timeout=0)` waits forever (falsy check). `job_queue` has no persistence (documented). `job["future"]` in `start_custom_index_job` (L557) is assigned onto whatever record is current, possibly a newer job's.

**Applied (B5, B6):**
- B5: the material prefetch now runs after the indexing try/finally, only if the job is still the stored one and `complete`, wrapped in its own best-effort try/except. No test covers this.
- B6: `SIM_SESSIONS` is evicted on session start (6 h TTL from `started_at`, cap 1000, oldest first; long sessions over 6 h would be dropped). `job_queue._jobs` prunes finished jobs after 1 h and beyond 500 on submit. `wait_for_job(timeout=0)` now returns immediately (`is not None` check). `start_custom_index_job` only attaches `future` to the record if its `job_id` still matches. `job_queue` remains non-persistent by design.

## 4. TLA+ specs
Files in this directory (not reproduced here to avoid drift): `SimSession.tla/.cfg` (B1; set `Guarded=TRUE` to verify the fix), `IndexJobs.tla/.cfg` (B2, B3; set `GuardStart=TRUE` to verify the B2 fix — B3 needs the per-workspace lock modelled separately).

## 5. Rule-over-abstraction recommendations
- Replace string statuses with one `Enum` + an explicit transition table (`ALLOWED = {queued:{running,error}, running:{complete,error}}`) and a single `transition(job, new)` helper that checks `job_id` and legality; ban direct `job["status"] =` assignment via a ruff/semgrep rule.
- Make the simulation session a small class with `answer()`/`advance()` methods enforcing `idx <= len(answers)`, protected by a per-session lock, instead of dicts mutated from endpoints.
- Collapse `index.json` + vector store into one versioned directory published by atomic rename, so "two files must match" becomes a single pointer swap.
- Add a TTL/size cap to `SIM_SESSIONS`.
