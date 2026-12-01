# Langfuse tracing

Status: steps 1-2 **done** (spike, core tracing: `qa.ask` trace with planner + qa generations); step 3 next.

## 1. Why

Today every LLM try writes one line to `logs/llm_calls.jsonl`: agent, model, provider, attempt, tokens, seconds,
error. That answers "how slow / how many tokens", but not:

| Question | Today |
|---|---|
| For *this* `/qa/ask` request: what did the planner decide, which chunks came back, what did Qwen get and say? | not visible: separate log lines, no request id, no text |
| Why was this answer wrong: bad retrieval or bad answer? | re-run by hand |
| Which step of a request is slow (planner, embedding, Qdrant, answer)? | only the LLM part is timed |
| Did the prompt change make answers better? | RAGAS numbers live in a JSON file, not next to the requests |

Langfuse gives one **trace** per request: a tree of the steps, each with time, input/output, tokens and errors,
plus **scores** (RAGAS) attached to the trace.

```
trace  qa.ask        user 7   tags [qa, planner]                         3.1 s
├─ span        plan                                                      0.4 s
│  └─ generation  planner   Llama-3.1-8B @ groq   312 → 28 tok           0.4 s
├─ span        retrieve     route=section sections=[project, personal_project]  9 chunks   0.2 s
└─ generation  qa           Qwen2.5-72B @ deepinfra  1404 → 96 tok       2.5 s
   scores: faithfulness 1.0, answer_relevancy 0.71    (from the RAGAS eval)
```

## 2. Where it runs: Langfuse Cloud (free plan), recommended

| Option | Fit |
|---|---|
| Self-host (docker compose) | ❌ needs **7 containers** (web, worker, AI gateway, Postgres, ClickHouse, Redis, MinIO) and **16 GiB RAM** minimum; this Mac has 8 GiB and already runs Postgres + Qdrant |
| **Langfuse Cloud, Hobby plan** | ✅ free, no install, EU region (`https://cloud.langfuse.com`); just 3 keys in `.env` |

The catch with Cloud: whatever we put in a trace **leaves the machine**. Resumes are personal data (standing rule:
don't log raw content). So content is behind a switch (section 4).

## 3. Library

`langfuse==5.2.0` (latest, 2026-11-05), pinned: the SDK was rewritten on OpenTelemetry in v3 and changed again in
v4/v5, so examples online are often for an older API. Needs `langchain-core>=1` (we have 1.7).

Pieces we use (Python SDK v5):

| Piece | For |
|---|---|
| `get_client()` | one client, reads `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL` |
| `@observe(capture_input=False, capture_output=False)` | a span per service function (we set safe input/output ourselves) |
| `start_as_current_observation(as_type="generation", ...)` | one generation per LLM try, in `BaseAgent.call_llm` |
| `propagate_attributes(user_id=..., tags=..., session_id=...)` | trace-level fields, inherited by every child |
| `create_score(trace_id=..., name=..., value=...)` | RAGAS scores onto the eval traces |
| `flush()` / `shutdown()` | on app shutdown (lifespan) and at the end of an eval script |

Not the LangChain `CallbackHandler`: it would trace the call, but not our retries / provider switch, and it would
always send the prompt text. One manual generation in `call_llm` covers all 5 agents and follows the content switch.

## 4. Privacy: what is sent

New setting `langfuse_capture_content: bool = False`.

| Sent | content **off** (default) | content **on** (dev, golden resumes only) |
|---|---|---|
| names of steps, times, errors (`error_name`, never the message) | ✅ | ✅ |
| model, provider, attempt, tokens | ✅ | ✅ |
| plan (route, sections), chunk ids, sections, scores, counts | ✅ | ✅ |
| user id (our number, **never email**) | ✅ | ✅ |
| question, prompt, chunk text, LLM output, JD / resume text | ❌ | ✅ |

Everything else stays as now: no keys in code, `.env` only; tracing is **off when the keys are missing** (tests,
CI, a fresh clone), so nothing is sent by accident and nothing breaks.

## 5. What gets traced

| Request | Trace | Steps inside |
|---|---|---|
| `POST /qa/ask` | `qa.ask` | `plan` (planner generation), `retrieve` (route, sections, n chunks, truncated, chunk ids + scores), `qa` generation |
| `POST /retriever/search` | `search` | `embed` (dense + sparse), `qdrant` (n hits) |
| `POST /documents/upload` | `resume.upload` | per file: `parse` (resume parser generation), `chunk` (n chunks per section), `embed`, `index` |
| `POST /jds/upload` | `jd.upload` | `extract_text`, `jd_parser` generation, `duplicate` (hit / new) |
| `POST /jds/{id}/match` | `jd.match` | `rank` (n resumes, semantic call, top scores), `explain` → one `match` generation per top candidate |
| evals (`answer_eval`, `ragas_eval`) | same traces | tags `eval`, `session_id` = run id (`ragas-2026-11-30-planner`), RAGAS scores on each trace |

Generation fields (per LLM **try**, so a retry shows as 2 generations, the failed one `level=ERROR`):
`name`=agent, `model`, `model_parameters` (max_tokens, temperature), `usage_details` (input/output tokens),
`metadata` (provider, attempt, prompt file + its short hash), input/output only with content on.

The prompt hash lets Langfuse group requests by prompt version: "answer relevancy before vs after the full-sentence
rule" becomes a filter, not two JSON files.

## 6. Code changes

| File | Change |
|---|---|
| `pyproject.toml` | `langfuse==5.2.0` (main dependency: the app sends traces, not only evals) |
| `app/core/config.py`, `.env.example` | `langfuse_public_key`, `langfuse_secret_key`, `langfuse_base_url`, `langfuse_capture_content=False`, `langfuse_sample_rate=1.0` |
| `app/core/tracing.py` | **new**: `tracing_on()`, `get_tracer()` (client or a no-op when off), `content(x)` (x or None by the switch), `trace_request(name, user, tags)` (root span + `propagate_attributes`), `current_trace_id()` |
| `app/main.py` | lifespan: `auth_check` once at start (log a warning, never fail), `flush()` at shutdown |
| `app/agents/base.py` | `call_llm`: a generation per try (the only place LLMs are called, so all 5 agents get it) |
| `app/services/qa_service.py` | `answer_question` → root `qa.ask`; `make_plan` / `fetch_chunks` → spans; result gets `trace_id` (internal, like `chunks`) |
| `retriever_service.py`, `embeddings.py` | spans with counts only |
| `document_service.py`, `jd_service.py`, `match_service.py` | root spans for upload / JD upload / match, child spans per step |
| `evals/ragas_eval.py`, `evals/answer_eval.py` | tags + session id; RAGAS scores → `create_score(trace_id=...)`; `flush()` at the end |
| `tests/test_tracing.py` | **new**, no network: off without keys; `content()` hides text when the switch is off; `call_llm` works and logs the same with tracing off; a fake exporter checks a `/qa/ask` trace has plan / retrieve / qa with no question text |

`logs/llm_calls.jsonl` stays: local, free, and what the token/latency numbers so far were measured on.

## 7. Order of work

1. ✅ **Spike**: `auth_check` ok; a test trace with span + retriever + generation + score arrived nested, with
   user / session on every step. v5 notes: reading traces back is `api.observations.get_many(trace_id=...,
   fields="core,basic,usage,model,metadata,io")` (there is no `api.trace.get`); keys come from settings, not
   `os.environ` (pydantic-settings reads `.env` itself), so the client is built with them explicitly.
2. ✅ `app/core/tracing.py` (`observation`, `trace_request`, `content`, `current_trace_id`, `check_connection`,
   `flush`), config + `.env.example`, lifespan (check at start, flush at shutdown), one generation per try in
   `call_llm`, root `qa.ask` in `answer_question` (`trace_id` in the result, internal). Exceptions are recorded by
   **type only** (`mark_error`): a message can echo request text. Tests: `tests/conftest.py` turns tracing off for
   every test (`.env` has real keys); `tests/test_tracing.py` (6, fake client). Live check: q01 → `qa.ask` with
   planner (groq, 546→14 tok) and qa (deepinfra, 831→35 tok), no text sent.
3. ✅ Spans for `/qa/ask` (`plan`, `retrieve` → `embed`, `qdrant`) and `/search` (root `search` → `embed`, `qdrant`). Counts and route only, no text. Gap spans so a trace adds up: `build_prompt`, `parse`, `check_sources` (under `qa.ask`), `retry_wait` (between LLM tries). Not traced: the login lookup before `qa.ask` starts.
4. Spans for resume upload, JD upload, match.
5. ✅ Evals: tags `eval` + `ragas` / `answer`, one session per run (`tracing.run_id`, e.g. `ragas-2026-12-01T10:30-planner`, also in the report JSON), `faithfulness` and `answer_relevancy` on each RAGAS trace (`tracing.score`), `flush()` at the end. Judge calls are not traced (own client). Next: measure the answer relevancy fix in Langfuse. Full suite 213 passed.

## 8. Risks

| Risk | Plan |
|---|---|
| resume text sent to a third party | content off by default; on only for dev with your own / golden resumes |
| Langfuse down or slow | SDK sends in the background (batched); a failed export is logged, never fails a request |
| API differs from online examples (v3/v4/v5) | pinned 5.2.0; spike checks the installed API first |
| free plan limit (Hobby: monthly event cap) | `langfuse_sample_rate`; evals are the bulk, ~250 observations per RAGAS run |
| tests send traces | tracing off without keys; tests never set them |
