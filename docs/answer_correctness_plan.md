# Answer correctness: FactualCorrectness + AnswerCorrectness

Status: **built** (2026-12-02), first full run pending. Follows RAGAS phase 3 (`docs/ragas_eval_plan.md`): the same
golden `reference` answers, now compared with the **answer** instead of the chunks.

## 1. Why

What we measured before, per question:

| Metric | Question it answers | Compares |
|---|---|---|
| faithfulness | does the answer only say what the chunks say? | answer ↔ chunks |
| answer_relevancy | does the answer address the question? | questions written from the answer ↔ question |
| context_recall | did retrieval fetch every fact of the reference? | reference ↔ chunks |
| context_precision | are the useful chunks ranked first? | reference ↔ chunks |

Missing: **did the answer say everything it should have?** Faithfulness can be 1.0 while the answer misses half the
facts (it only checks what was said). Answer relevancy is skewed on "Who …?" questions (judge writes "What did Yogesh
build?", bge cosine 0.44, debug run 2026-12-01). A reference-based answer metric closes that gap.

Together with context recall it says **where** a fact was lost:

| context_recall (chunks have it?) | reference_coverage (answer has it?) | Where the fact was lost |
|---|---|---|
| high | high | nowhere ✅ |
| low | low | retrieval (search / planner / top_k), e.g. q11 AELMS not in the top 5 |
| high | low | the answer model dropped it (answer prompt) |
| low | high | can't happen unless the answer adds facts not in the chunks: check faithfulness |

## 2. TP, FP, FN

Counts of **claims** (single facts), sorted by the judge LLM comparing our answer with the reference. Code only counts.

- **TP** (true positive): a fact in our answer that is also in the reference
- **FP** (false positive): a fact in our answer that is not in the reference
- **FN** (false negative): a fact in the reference that is missing from our answer

Example, q11 "What did the candidate do at Tradeindia?"
- Reference: *"At Tradeindia Yogesh built AELMS, a real-time chatting system, and a Sales Force Automation platform.
  He also received a Best Employee Award."*
- Answer: *"At Tradeindia Yogesh built a real-time chat system with WebSockets and a Sales Force Automation platform
  using Django + Postgres."*

| Answer claim (check 1: in the reference?) | | Reference claim (check 2: in the answer?) | |
|---|---|---|---|
| built a real-time chat system | ✅ TP | built AELMS | ❌ FN |
| the chat system uses WebSockets | ❌ FP | built a real-time chatting system | ✅ |
| built Sales Force Automation | ✅ TP | built Sales Force Automation | ✅ |
| it uses Django + Postgres | ❌ FP | received a Best Employee Award | ❌ FN |

TP 2, FP 2, FN 2 → precision = TP / (TP + FP) = 0.5, recall = TP / (TP + FN) = 0.5, F1 = 0.5.
reference_coverage = reference claims found / reference claims = 2 / 4 = 0.5.

## 3. The metrics (RAGAS 0.4.4, as installed)

### FactualCorrectness → `factual_correctness` (F1) and `reference_coverage` (ours)

1. Split the **answer** into claims, check each against the **reference** → TP / FP.
2. Split the **reference** into claims, check each against the **answer** → FN.
3. Score: F1 of precision and recall.

RAGAS has a `mode` setting (precision / recall / f1) that picks which formula becomes the score. **We keep the
default, f1.** (Mode precision would also skip check 2, which coverage needs.) 4 judge calls per question.

**Why `reference_coverage` too.** F1 mixes "said something not in the reference" with "missed something", and each
half is off for us:

- **Precision is against the reference, not the resume.** The judge only sees the reference sentence. q21: reference
  *"Yogesh is based in Delhi, India."*, answer *"Yogesh is based in Delhi, India, and works as a Senior Software
  Engineer."* → the second claim is true (it's in the resume) but not in the reference: FP, precision 0.5. Our
  references are one-liners, so detailed answers lose precision. (Wrong facts are caught better by faithfulness,
  which checks against the chunks.)
- **RAGAS recall mixes two claim lists**: TP is counted on the answer's claims, FN on the reference's. Reference
  *"Yogesh built a real-time chat system with WebSockets at Tradeindia, and built AELMS."* (2 facts), answer
  *"Yogesh built a chat system. It was real-time. It used WebSockets. It was at Tradeindia."* → TP 4, FN 1,
  recall 0.8, though the answer missed AELMS: it covers 1 of 2 reference facts.

`reference_coverage` = reference claims found in the answer / reference claims, counted on check 2 only (RAGAS
computes it and drops it: no extra call). It is the direct answer to "did the answer miss something?" and the
**main number** here; `factual_correctness` is kept to compare with RAGAS numbers elsewhere.

### AnswerCorrectness → `answer_correctness`

1. Write statements from the answer, and from the reference (2 judge calls, the question given as context).
2. One judge call sorts them into TP / FP / FN at once → F1 = **factuality**.
3. bge cosine between the whole answer and the whole reference = **similarity**.
4. Score = 0.75 × factuality + 0.25 × similarity (RAGAS default `weights=[0.75, 0.25]`, kept).

3 judge calls + 2 embeddings per question. bge's scale is compressed (unrelated questions ~0.4, paraphrases ~0.9,
calibration 2026-12-01), so the similarity part lifts every score a little and separates little: factuality and
similarity are both kept in the details.

Both metrics match claims against the reference, in different ways (two NLI checks vs one TP/FP/FN sort). Running
both shows whether they agree; if they do, keep the simpler one later (FactualCorrectness, no embeddings).

## 4. Which questions

| Questions | Reference | Correctness scores | Context scores |
|---|---|---|---|
| 25 answerable (`retrieval_golden.json`) | the one-line `reference` from phase 3 | ✅ | ✅ |
| 12 list (`answer_golden.json`) | built from `items`: *"give me all projects user has worked upon: Alpha Zulu, QC, IHRE, …"* (the question + the first spelling of each item) | ✅ | ❌ (one judge call per chunk: up to 40 chunks on a section route) |
| 9 no-answer, and answers with found=false | none | ❌ skipped | ❌ skipped |

For list questions `answer_eval.py` already measures item recall in code (exact string match). Coverage is the LLM
version: it also accepts "Real-time Chatting System" for "Real-time Chatting".

## 5. Where it goes

### Report (`outputs/evals/<date>__ragas__<mode>.json`, terminal)

Per question: `reference_coverage`, `factual_correctness`, `answer_correctness`, `answer_claims` (each: in the
reference?), `reference_claims` (each: in the answer?), and `answer_correctness_details` (AnswerCorrectness' TP / FP /
FN statements, factuality, similarity).

Summary table: two more columns, `coverage` and `factual` (`answer_correctness` in the JSON summary, not the table).
New section **"reference_coverage < 1"**: each such question, the reference facts missing from the answer, and its
context_recall next to it.

### Langfuse (scores on the question's `qa.ask` trace)

| Score | Comment | Metadata |
|---|---|---|
| `reference_coverage` | "missing from the answer: …" | `{"n_reference_claims", "n_missing"}` |
| `factual_correctness` | "not in the reference: … \| missing from the answer: …" | `{"tp", "fp", "fn"}` |
| `answer_correctness` | "TP: … \| FP: … \| FN: …" | `{"factuality", "similarity"}` |

Filter in Langfuse: tag `eval`, sort by `reference_coverage`, open the trace, read what was missed.

## 6. Code changes

| File | Change |
|---|---|
| `evals/answer_eval.py` | `build_questions`: list questions get a `reference` built from `items` |
| `evals/ragas_eval.py` | `factual_correctness(sample, metric)`: RAGAS's steps (`_decompose_claims`, `_verify_claims`) run here to keep each claim's verdict, + coverage; `answer_correctness(sample, metric)`: its steps (`_generate_statements`, `_classify_statements`, `_compute_f1_score`, `_calculate_similarity`) to keep TP / FP / FN and both parts; `judge_correctness` calls both; `run_one`: correctness when the sample has a reference, context only for answerable questions; summary, report section, Langfuse scores |
| `tests/test_ragas_eval.py` | fake judge, no network: our score == RAGAS `ascore` for both metrics (an upgrade that changes the scoring fails here); coverage on the chat example above; list reference built from items |

Same pattern as faithfulness / relevancy / context: private RAGAS methods are fine with `ragas==0.4.4` pinned; the
tests catch a rename.

## 7. Cost

| | Judge calls per question | Full run |
|---|---|---|
| FactualCorrectness | 4 | ~150 (37 questions) |
| AnswerCorrectness | 3 (+ 2 bge embeddings) | ~110 |
| before: faithfulness 2 + relevancy 3 (37), context 1 + ~5 (25) | | ~335 |

A full run goes from ~335 to ~595 judge calls (cerebras, gpt-oss-120b). `--only q11 l01` stays the cheap way to look
at a few questions.

## 8. Decisions

1. List questions: reference built from `items` (37 scored, not 25).
2. Main number: `reference_coverage`; `factual_correctness` (F1) and `answer_correctness` next to it.
3. References stay one line for now; read precision (inside F1) with that in mind. Fuller references later would
   make precision, and so F1, meaningful.

## 9. Order of work

1. ✅ Plan, decisions.
2. ✅ List references from items, FactualCorrectness + coverage, AnswerCorrectness, report, Langfuse, tests.
3. Full run, planner mode. Write the numbers here; discuss the low ones (retrieval vs answer, section 1 table)
   before changing anything.

## 10. First check: 3 questions (2026-12-02, session `ragas-2026-12-02T14:16-planner`)

| id | coverage | factual | answer_correctness | ctx_recall | Reference claims the judge wrote |
|---|---|---|---|---|---|
| q11 Tradeindia | 0.00 | 0.00 | 0.22 | 0.50 | 2: "built AELMS, a … chatting system, and a Sales Force Automation platform" (one claim), "received a Best Employee Award" |
| q21 Delhi | 0.00 | 0.67 | 0.95 | 1.00 | 1: "Yogesh is based in Delhi, India." |
| l01 all projects | 0.00 | 0.00 | 0.90 | – | 1: "worked on projects Alpha Zulu, QC, IHRE, … AI Job Search Agent" (all 9 in one claim) |

Coverage is 0 on all three, and FactualCorrectness disagrees with AnswerCorrectness (l01: 0.00 vs 0.90). Possible
causes, not yet fixed (to discuss):

1. **Claims too coarse (RAGAS default `atomicity="low"`).** The judge kept a list as one claim (l01: 9 projects;
   q11: 3 projects). A claim counts only if the answer holds all of it, so missing one project makes the whole claim
   fail: coverage becomes all-or-nothing. `atomicity="high"` asks for one fact per claim.
2. **FactualCorrectness doesn't see the question.** Check 2 asks "does the answer support *Yogesh is based in Delhi*?"
   and the answer (markers stripped) is only "Yogesh". With the question "Who is based in Delhi?" next to it, it would.
   AnswerCorrectness passes the question to the judge, which is why it gives q21 0.95. This is the short-answer
   problem seen in answer relevancy again.
3. q11 is also a real retrieval miss (ctx_recall 0.50, AELMS not in the top 5), so some of its 0 is genuine.

### Fix 1: `atomicity="high"` (2026-12-02, session `ragas-2026-12-02T14:38-planner`)

Done: `FactualCorrectness(llm=llm, atomicity="high")`. The claims are now one fact each (l01: 1 claim → 9, "User has
worked on Alpha Zulu.", "… QC.", …; q11: 2 → 4). **Coverage is still 0.00 on all three**, and factual_correctness
went to 0.0 on all three, while answer_correctness stays high (q21 0.95, l01 0.94). So cause 2 is the main one: the
judge checks "User has worked on Alpha Zulu" against the answer **alone**, and the answer lists "Alpha Zulu -
Centralized Authorization Service [1] …" with no subject; q21's answer is only "Yogesh". Read without the question,
the answer doesn't state who did what, so no reference claim is supported. AnswerCorrectness gives the judge the
question, and finds the same facts (TP).

### Fix 2: coverage reads the question (2026-12-02, session `ragas-2026-12-02T16:06-planner`)

Done: the reference claims are checked twice. Against the **answer alone** → FN for `factual_correctness` (standard
RAGAS, unchanged). Against **"Question: … Answer: …"** → `reference_coverage` (ours). +1 judge call per question.
Each reference claim keeps both verdicts: `in_answer` (with the question) and `in_answer_alone`.

| id | coverage before → after | factual | ctx_recall | Missing from the answer |
|---|---|---|---|---|
| q11 Tradeindia | 0.00 → 0.50 | 0.0 | 0.50 | AELMS, Best Employee Award (both not in the top 5 chunks: retrieval, cause 3) |
| q21 Delhi | 0.00 → 1.00 | 0.0 | 1.00 | – |
| l01 all projects | 0.00 → 1.00 | 0.0 | – | – |

Coverage now agrees with answer_correctness. `factual_correctness` stays 0 on short / subject-less answers: read it
as "strict, the answer read alone".
