# Video Summarizer — Revised Implementation Plan

> Supersedes the original `video_summarizer_plan.docx`. This version trims the
> scope to what actually ships and what actually signals skill to recruiters.
> The headline change: **speaker diarization is cut**, and the **Q&A retrieval
> layer (hybrid search + reranking) becomes the technical centerpiece** instead
> of relying on map-reduce alone.

---

## 1. Scope decisions (what changed and why)

| Area | Original plan | This plan | Rationale |
|------|---------------|-----------|-----------|
| Speaker diarization (pyannote) | Core Stage 2 | **Cut** → future work | Biggest source of complexity/fragility (gated HF model, GPU, timestamp alignment) and orthogonal to the RAG story. |
| Whisper | Local `large-v3` + faster-whisper | **API only (BYOK)** | Already how the current code works; avoids torch/CUDA for zero portfolio benefit. |
| Vector store | ChromaDB (dev) + Qdrant/Docker (prod) | **ChromaDB only** | Local persistence is enough; Qdrant noted as "how I'd scale" in README. |
| Async jobs | Implied queue + polling | **FastAPI `BackgroundTasks` + SQLite job table** | No Celery/Redis. |
| Summarization | Map-reduce | **Map-reduce kept for Flow 1** | Fine for a one-shot summary; not the showcase. |
| Q&A retrieval | Plain top-k vector search | **Hybrid (dense + BM25) → RRF → cross-encoder rerank** | This is the recognizable "advanced RAG" signal and the centerpiece. |
| Chunking | Sliding window + semantic | **Sliding window (Flow 1) + semantic chunking (Flow 2)** | Kept; semantic chunking is an easy, high-signal win. |

**Future work (explicitly out of scope, documented in README):** diarization,
RAPTOR hierarchical summarization, Qdrant + metadata filtering, local Whisper.

---

## 2. The two flows

Both flows share **ingestion** and **transcription**. They diverge after the
transcript exists.

### Flow 1 — Quick Summary (stateless)
`URL → audio → transcript → sliding-window chunks → map-reduce summary`
Nothing persisted. Returns a structured summary with timestamped chapters
directly in the response. This is the default mode.

### Flow 2 — Deep Dive (stateful, the RAG knowledge base)
`URL → audio → transcript → semantic chunks → embed + index → Q&A`
Transcript + chunk embeddings persisted to ChromaDB keyed on a URL hash.
Exposes `/ask` for natural-language questions answered with cited timestamps.

**Transcript caching:** if a URL already ran through Flow 1, Flow 2 reuses the
cached transcript and skips re-transcription (don't pay Whisper twice).

---

## 3. Pipeline stages

### Stage 1 — Ingestion (mostly built)
- `yt-dlp` downloads best audio stream (YouTube/Vimeo/Loom + local upload).
- `ffmpeg` → 16kHz mono WAV.
- Intermediate raw file deleted; final WAV returned.
- *Existing code: `app/services/ingestion.py` — has bugs to fix (see §8).*

### Stage 2 — Transcription (mostly built)
- Whisper API (`verbose_json`) → list of `{text, start, end}` segments.
- BYOK: API key + optional base URL from request headers.
- *Existing code: `app/services/transcription.py` — looks complete.*

### Stage 3 — Chunking + Summarization (partially built)
- **Sliding-window chunking** (token-based via `tiktoken`, ~800 tokens, 20%
  overlap) — used by both flows for the map-reduce summary.
- **Semantic chunking** (Flow 2 only): embed sentences, detect cosine-similarity
  drops between adjacent sentences as topic boundaries → chapter-like segments.
- **Map-reduce summary:** map = summarize each chunk (timestamps in prompt);
  reduce = synthesize chunk summaries into structured chapters.
- *Existing code: `app/services/summarization.py` — chunking + map/reduce drafted
  but the orchestrator is unfinished and there's a duplicated LLM call (see §8).*

### Stage 4 — Embedding + RAG Q&A (not built) — **the centerpiece**
Indexing (once per video, Flow 2):
1. Embed each semantic chunk (`text-embedding-3-small` via API, or `BGE-M3`
   locally via `sentence-transformers` — user choice).
2. Store vector + metadata (`start_ts`, `end_ts`, `chunk_text`) in ChromaDB.
3. Build a **BM25 index** over the same chunks (in-memory, e.g. `rank_bm25`).

Query (per question):
1. **Dense retrieval** — embed the query, cosine top-N from ChromaDB.
2. **Sparse retrieval** — BM25 top-N over the same chunks.
3. **Reciprocal Rank Fusion (RRF)** — fuse the two ranked lists into one.
4. **Cross-encoder rerank** — `cross-encoder/ms-marco-MiniLM-L-6-v2` rescores the
   fused top-K against the query; keep the best `k` (≈4–6).
5. **Cited answer** — inject reranked chunks (with timestamps) into the prompt;
   LLM answers and cites the `start_ts` of each source chunk → frontend renders
   "jump to 14:23" links.

This is the part to write up carefully in the README — it's the recruiter hook.

---

## 4. API surface (FastAPI)

| Method / path | Flow | Behaviour |
|---------------|------|-----------|
| `POST /summarize` | 1 | Stateless. URL + model config in headers → returns summary directly. Sync for short videos; `BackgroundTasks` + job id for long ones. |
| `POST /index` | 2 | Kicks off indexing as a background task; returns `job_id` immediately. |
| `GET /status/{job_id}` | 2 | `queued / transcribing / chunking / embedding / complete / error` + progress %. |
| `POST /ask/{job_id}` | 2 | NL question → hybrid+rerank retrieval → cited answer with timestamps. |
| `GET /health` | — | Liveness check. |

**BYOK headers:** `X-API-Key` (required), `X-Base-URL` (optional, for
OpenRouter/Groq/etc.). Keys are read per-request, never logged or persisted.

---

## 5. Data models (Pydantic)

```
Segment        { text: str, start: float, end: float }
Chunk          { text: str, start_ts: float, end_ts: float }
Chapter        { start_ts: float, end_ts: float, title: str, summary_text: str }
SummarizeRequest { url, whisper_model, llm_model }
IndexRequest     { url, whisper_model, llm_model, embedding_model }
AskRequest       { question: str, k: int = 5 }
Citation         { start_ts: float, end_ts: float, chunk_text: str }
AskResponse      { answer: str, citations: list[Citation] }
JobStatus        { job_id, state, progress, error? }
```

---

## 6. Tech stack / dependencies

`fastapi`, `uvicorn`, `pydantic`, `python-multipart`, `yt-dlp`, `openai`,
`tiktoken`, `sentence-transformers`, `chromadb`, `rank-bm25`,
`numpy`. (ffmpeg is a system binary.) `requirements.txt` currently lists only
`yt_dlp` + `pathlib` and must be rewritten.

---

## 7. Proposed repo structure

```
app/
  main.py                 # FastAPI app + router include (MISSING)
  api/endpoints.py        # routes (exists, broken)
  core/config.py          # settings, model registry (core/ empty)
  models/schemas.py       # all Pydantic models (rename/expand requests.py)
  services/
    ingestion.py          # exists
    transcription.py      # exists
    chunking.py           # split out: sliding-window + semantic
    summarization.py      # map-reduce orchestrator (finish)
    embedding.py          # embed chunks (new)
    vectorstore.py        # ChromaDB wrapper (new)
    retrieval.py          # hybrid + RRF + rerank (new) — centerpiece
    qa.py                 # build RAG prompt, cited answer (new)
    jobs.py               # SQLite job-status store (new)
  __init__.py files       # MISSING throughout
README.md
requirements.txt
```

---

## 8. Current code — what to fix before building forward

1. **`summarization.py:98`** — file ends mid-line on `run_summarization_pipeline`;
   the orchestrator is unwritten (syntax error → nothing imports).
2. **`summarization.py:87-91`** — `synthesize_chapters` calls the LLM twice; the
   first result is discarded. Delete the duplicate.
3. **`endpoints.py`** — no imports; references `SummmarizeRequest` (typo, 3 m's)
   and `ingest_viodeo_url` (typo). Wire to real names.
4. **`ingestion.py:31`** — `convert_to_wav` uses `output_dir` but the param is
   `output_file`; will `NameError`. Also `ingest_video_url` passes `temp_dir` as
   the second arg — signature mismatch.
5. **Missing scaffolding** — no `main.py`, no `__init__.py` files, `app/core/`
   empty.
6. **`requirements.txt`** — rewrite per §6 (drop stdlib `pathlib`).
7. **Endpoint is a Stage-1 stub** — returns file size and stops; never calls
   transcription/summarization.

---

## 9. Build order (each step = a working artifact)

1. **Repair + scaffold** — fix §8 bugs, add `main.py` + `__init__.py`,
   rewrite `requirements.txt`. Goal: app imports and boots.
2. **Flow 1 end-to-end** — finish `run_summarization_pipeline`, wire `/summarize`
   to ingestion → transcription → sliding-window chunk → map-reduce. Goal:
   "URL in → summary out" actually runs.
3. **Semantic chunking** — add to `chunking.py`; used by Flow 2.
4. **Indexing** — `embedding.py` + `vectorstore.py` (ChromaDB) + BM25 index;
   `/index` + `/status` with `BackgroundTasks` + SQLite job store.
5. **Hybrid retrieval + rerank** — `retrieval.py` (dense + BM25 + RRF + cross-
   encoder), `qa.py`, wire `/ask`. **The centerpiece — test on a known video.**
6. **Transcript caching** — reuse Flow 1 transcript in Flow 2.
7. **README** — write up the retrieval architecture; document future work
   (diarization, RAPTOR, Qdrant).
8. **Frontend (optional)** — Chrome extension / web app with the two-flow
   selector and BYOK settings.

---

## 10. Future work (documented, not built)
- Speaker diarization (pyannote) with Whisper↔speaker timestamp alignment.
- RAPTOR: recursive cluster-and-summarize tree unifying summary + multi-level retrieval.
- Qdrant + metadata filtering (e.g. filter by speaker) + Docker deployment.
- Local Whisper / faster-whisper for offline transcription.
