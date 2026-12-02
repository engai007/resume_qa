"""RAGAS eval of /qa/ask answers: is every claim supported by the chunks, and does the answer address the question?
See docs/ragas_eval_plan.md.

    uv run python evals/ragas_eval.py                      # planner on, judge on cerebras
    uv run python evals/ragas_eval.py --mode plain         # planner off
    uv run python evals/ragas_eval.py --provider groq      # judge on the fallback provider
    uv run python evals/ragas_eval.py --only q04 l01       # a few questions

Questions: the answerable golden questions + the list questions (same as answer_eval.py). Skipped: the "not found"
golden questions, and answers that came back found=false (nothing to judge).

Per question:
  faithfulness      supported claims / all claims, judged against EVERY chunk the answer model saw (header included)
  answer_relevancy  how well questions written from the answer match the real one (bge cosine; read it relatively)
Answerable questions (they have a golden `reference` in evals/retrieval_golden.json) also get:
  context_recall    reference statements found in the chunks / all reference statements (did retrieval fetch it all?)
  context_precision average precision of the chunks' useful (1) / not useful (0) verdicts (useful chunks ranked first?)
Answerable + list questions (list: reference built from the golden items) also get (docs/answer_correctness_plan.md):
  reference_coverage   reference claims found in the answer / reference claims (did the answer miss something?)
  factual_correctness  RAGAS FactualCorrectness, F1 of the answer's claims vs the reference's
  answer_correctness   RAGAS AnswerCorrectness: 0.75 * TP/FP/FN F1 + 0.25 * bge similarity to the reference
Each question: 1-2 app LLM calls + ~5 judge calls (+1 + one per chunk for context, +7 for correctness).
Saves outputs/evals/<date>__ragas__<mode>.json (questions, answers, scores, unsupported claims; no chunk text).
Every score also goes on the question's Langfuse trace, with the details as the score's comment.
"""
import argparse
import asyncio
import json
import math
import re
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evals.ragas_adapters import BgeEmbeddings, judge_model_name, make_judge  # noqa: E402  (sets RAGAS_DO_NOT_TRACK)
import numpy as np  # noqa: E402
from ragas.metrics.collections import (AnswerCorrectness, AnswerRelevancy, ContextPrecision, ContextRecall,  # noqa: E402
                                       FactualCorrectness, Faithfulness)
from ragas.metrics.utils import fbeta_score  # noqa: E402
from ragas.metrics.collections.answer_relevancy.util import AnswerRelevanceInput, AnswerRelevanceOutput  # noqa: E402
from ragas.metrics.collections.context_precision.util import ContextPrecisionInput, ContextPrecisionOutput  # noqa: E402
from ragas.metrics.collections.context_recall.util import ContextRecallInput, ContextRecallOutput  # noqa: E402

from app.agents.planner_agent import PlannerAgent  # noqa: E402
from app.agents.qa_agent import QAAgent, format_chunk  # noqa: E402
from app.core import tracing  # noqa: E402
from app.db.database import engine  # noqa: E402
from app.db.qdrant import qdrant  # noqa: E402
from app.services.qa_service import answer_question  # noqa: E402
from evals.answer_eval import eval_user, load_questions  # noqa: E402

CONCURRENCY = 3
LOW_FAITHFULNESS = 0.9  # below this: read the question (plan §6)
LOWEST_RELEVANCY = 8  # print this many lowest answer_relevancy questions, with the questions the judge wrote
METRICS = ("faithfulness", "answer_relevancy", "context_recall", "context_precision",
           "reference_coverage", "factual_correctness", "answer_correctness")

MARKERS = re.compile(r"\s*\[\d+(?:\s*,\s*\d+)*\]")


def strip_markers(answer: str) -> str:
    """"Asha used RabbitMQ [1], [2]." -> "Asha used RabbitMQ." The judge splits the answer into claims; the
    [n] markers aren't claims, only noise."""
    return MARKERS.sub("", answer).strip()


def to_sample(q: dict, result: dict) -> tuple[dict | None, str | None]:
    """-> (RAGAS sample, None) or (None, why skipped)."""
    if q["kind"] == "no_answer":
        return None, "no_answer question"
    if not result["found"]:
        return None, "answer not found"
    return {"user_input": q["question"],
            "response": strip_markers(result["answer"]),
            "reference": q.get("reference"),  # the golden one-line answer; list questions have none
            # every chunk the model saw, exactly as it saw it (the candidate name is only in the header)
            "retrieved_contexts": [format_chunk(n, c) for n, c in enumerate(result["chunks"], start=1)]}, None


def number(x) -> float | None:
    return None if x is None or (isinstance(x, float) and math.isnan(x)) else round(float(x), 2)


async def relevancy(question: str, response: str, rel: AnswerRelevancy) -> tuple[float, list[dict]]:
    """AnswerRelevancy.ascore's steps, done here to keep what ascore drops: each question the judge wrote from the
    answer, its similarity to the real question, and its noncommittal flag. Same score as ascore (a test checks).
    -> (score, [{"question", "similarity", "noncommittal"}])"""
    written = []
    for _ in range(rel.strictness):
        out = await rel.llm.agenerate(rel.prompt.to_string(AnswerRelevanceInput(response=response)),
                                      AnswerRelevanceOutput)
        if out.question:
            written.append(out)
    if not written:
        return 0.0, []
    real = np.asarray(await rel.embeddings.aembed_text(question))
    vecs = np.asarray(await rel.embeddings.aembed_texts([w.question for w in written]))
    sims = vecs @ real / (np.linalg.norm(vecs, axis=1) * np.linalg.norm(real))
    all_noncommittal = all(w.noncommittal for w in written)
    score = 0.0 if all_noncommittal else float(sims.mean())
    return score, [{"question": w.question, "similarity": number(s), "noncommittal": bool(w.noncommittal)}
                   for w, s in zip(written, sims)]


async def judge(sample: dict, faith: Faithfulness, rel: AnswerRelevancy) -> dict:
    """Faithfulness in its two steps (claims, then verdicts) to keep each claim's verdict, which ascore drops."""
    statements = await faith._create_statements(sample["user_input"], sample["response"])
    claims = []
    if statements:
        verdicts = await faith._create_verdicts(statements, "\n".join(sample["retrieved_contexts"]))
        claims = verdicts.statements
    rel_score, generated = await relevancy(sample["user_input"], sample["response"], rel)
    return {"faithfulness": number(sum(c.verdict for c in claims) / len(claims)) if claims else None,
            "answer_relevancy": number(rel_score),
            "generated_questions": generated,
            "n_claims": len(claims),
            "unsupported": [{"claim": c.statement, "reason": c.reason} for c in claims if not c.verdict]}


async def context_recall(sample: dict, metric: ContextRecall) -> tuple[float | None, list[str]]:
    """ContextRecall.ascore's step, keeping what ascore drops: the reference statements the chunks don't hold.
    -> (share of reference statements found in the chunks, [statements not found])"""
    out = await metric.llm.agenerate(metric.prompt.to_string(ContextRecallInput(
        question=sample["user_input"], context="\n".join(sample["retrieved_contexts"]), answer=sample["reference"])),
        ContextRecallOutput)
    if not out.classifications:
        return None, []
    found = [c.attributed for c in out.classifications]
    return sum(found) / len(found), [c.statement for c in out.classifications if not c.attributed]


async def context_precision(sample: dict, metric: ContextPrecision) -> tuple[float, list[int]]:
    """ContextPrecision.ascore's steps, keeping each chunk's verdict (1 = useful for the reference answer), in the
    order the answer model saw them. Score = average precision: high when the useful chunks come first.
    One judge call per chunk."""
    verdicts = []
    for chunk in sample["retrieved_contexts"]:
        out = await metric.llm.agenerate(metric.prompt.to_string(ContextPrecisionInput(
            question=sample["user_input"], context=chunk, answer=sample["reference"])), ContextPrecisionOutput)
        verdicts.append(out.verdict)
    return metric._calculate_average_precision(verdicts), verdicts


async def judge_context(sample: dict, recall: ContextRecall, precision: ContextPrecision) -> dict:
    """Retrieval quality against the golden reference answer (only questions that have one)."""
    rec, missing = await context_recall(sample, recall)
    prec, verdicts = await context_precision(sample, precision)
    return {"context_recall": number(rec), "missing_from_chunks": missing,
            "context_precision": number(prec), "chunk_verdicts": verdicts}


async def check_claims(text: str, against: str, metric: FactualCorrectness) -> list[dict]:
    """One FactualCorrectness check: split `text` into claims, then the judge says whether `against` supports each.
    -> [{"claim", "ok"}]"""
    claims = await metric._decompose_claims(text)
    if not claims:
        return []
    verdicts = await metric._verify_claims(claims, against)
    return [{"claim": v.statement, "ok": bool(v.verdict)} for v in verdicts.statements]


async def factual_correctness(sample: dict, metric: FactualCorrectness) -> dict:
    """FactualCorrectness (mode f1, the default) in its two checks, keeping each claim's verdict, + reference_coverage.
    See docs/answer_correctness_plan.md §3: RAGAS's recall counts TP on the answer's claims and FN on the
    reference's, so the clean "did the answer miss something?" is coverage, counted on the reference's claims only."""
    answer_claims = await check_claims(sample["response"], sample["reference"], metric)  # TP / FP
    reference_claims = await check_claims(sample["reference"], sample["response"], metric)  # FN (RAGAS, answer alone)
    # coverage: the same reference claims, checked against the question + answer. A short answer like "Yogesh" only
    # supports "Yogesh is based in Delhi" next to its question "Who is based in Delhi?" (plan §10, cause 2)
    with_question = f"Question: {sample['user_input']}\nAnswer: {sample['response']}"
    covered = []
    if reference_claims:
        verdicts = await metric._verify_claims([c["claim"] for c in reference_claims], with_question)
        covered = [bool(v.verdict) for v in verdicts.statements]
    tp = sum(c["ok"] for c in answer_claims)
    fp = len(answer_claims) - tp
    fn = sum(not c["ok"] for c in reference_claims)
    return {"factual_correctness": number(np.round(fbeta_score(tp, fp, fn, metric.beta), 2)),
            "reference_coverage": number(sum(covered) / len(covered)) if covered else None,
            "answer_claims": [{"claim": c["claim"], "in_reference": c["ok"]} for c in answer_claims],
            "reference_claims": [{"claim": c["claim"], "in_answer": ok, "in_answer_alone": c["ok"]}
                                 for c, ok in zip(reference_claims, covered)]}


async def answer_correctness(sample: dict, metric: AnswerCorrectness) -> dict:
    """AnswerCorrectness' steps, keeping the TP / FP / FN statements and both parts of the score.
    Score = weights[0] * factuality (F1 of TP / FP / FN) + weights[1] * similarity (bge, answer vs reference)."""
    question, answer, reference = sample["user_input"], sample["response"], sample["reference"]
    answer_statements = await metric._generate_statements(question, answer)
    reference_statements = await metric._generate_statements(question, reference)
    tp, fp, fn = [], [], []
    factuality = 1.0  # what RAGAS does when either side has no statements
    if answer_statements and reference_statements:
        sorted_ = await metric._classify_statements(question, answer_statements, reference_statements)
        factuality = metric._compute_f1_score(sorted_)
        tp, fp, fn = ([s.statement for s in group] for group in (sorted_.TP, sorted_.FP, sorted_.FN))
    similarity = await metric._calculate_similarity(answer, reference) if metric.weights[1] else 0.0
    score = float(np.average([factuality, similarity], weights=metric.weights))
    return {"answer_correctness": number(score),
            "answer_correctness_details": {"tp": tp, "fp": fp, "fn": fn,
                                           "factuality": number(factuality), "similarity": number(similarity)}}


async def judge_correctness(sample: dict, factual: FactualCorrectness, correctness: AnswerCorrectness) -> dict:
    """Is the answer right and complete, against the golden reference answer (questions that have one)."""
    return {**await factual_correctness(sample, factual), **await answer_correctness(sample, correctness)}


def correctness_scores(row: dict) -> list[tuple[str, float | None, str | None, dict]]:
    """(name, value, comment, metadata) for the three correctness scores on the Langfuse trace."""
    missing = [c["claim"] for c in row.get("reference_claims", []) if not c["in_answer"]]  # coverage: with the question
    fn = [c["claim"] for c in row.get("reference_claims", []) if not c["in_answer_alone"]]  # RAGAS F1: answer alone
    extra = [c["claim"] for c in row.get("answer_claims", []) if not c["in_reference"]]
    d = row.get("answer_correctness_details") or {"tp": [], "fp": [], "fn": []}

    def joined(label, xs):
        return f"{label}: {' | '.join(xs)}" if xs else None

    fc_comment = " || ".join(x for x in (joined("not in the reference", extra), joined("missing from the answer", fn)) if x)
    ac_comment = " || ".join(x for x in (joined("TP", d["tp"]), joined("FP", d["fp"]), joined("FN", d["fn"])) if x)
    n_tp = sum(c["in_reference"] for c in row.get("answer_claims", []))
    return [
        ("reference_coverage", row.get("reference_coverage"), joined("missing from the answer", missing),
         {"n_reference_claims": len(row.get("reference_claims", [])), "n_missing": len(missing)}),
        ("factual_correctness", row.get("factual_correctness"), fc_comment or None,
         {"tp": n_tp, "fp": len(extra), "fn": len(fn)}),
        ("answer_correctness", row.get("answer_correctness"), ac_comment or None,
         {"factuality": d.get("factuality"), "similarity": d.get("similarity")}),
    ]


def relevancy_comment(generated: list[dict]) -> str:
    """"0.91 Who built a chat system? | 0.38 noncommittal What did Yogesh build?" for the Langfuse score."""
    return " | ".join(f"{g['similarity']} {'noncommittal ' if g['noncommittal'] else ''}{g['question']}"
                      for g in generated)


async def run_one(q, user, qa, planner, faith, rel, top_k, sem, session_id=None, ctx=None, corr=None) -> dict:
    """ctx: (ContextRecall, ContextPrecision), on answerable questions (a list question's section route can bring
    40 chunks: one judge call each). corr: (FactualCorrectness, AnswerCorrectness), on every question with a
    golden reference (answerable + list)."""
    async with sem:
        start = time.perf_counter()
        row = {"id": q["id"], "type": q["type"], "question": q["question"]}
        try:
            result = await answer_question(user, q["question"], qa, top_k, q["hashes"], planner,
                                           tags=["eval", "ragas"], session_id=session_id)
        except Exception as e:
            return {**row, "skipped": f"answer error {type(e).__name__}"}
        sample, skipped = to_sample(q, result)
        row.update(answer=result["answer"], n_chunks=len(result["chunks"]),
                   route=(result["plan"] or {}).get("route"))
        if skipped:
            return {**row, "skipped": skipped}
        try:
            row.update(await judge(sample, faith, rel))
            if ctx and sample["reference"] and q["kind"] == "answerable":
                row.update(await judge_context(sample, *ctx))
            if corr and sample["reference"]:
                row.update(await judge_correctness(sample, *corr))
        except Exception as e:  # judge down / bad structured output: left out of the averages, not fatal
            row["error"] = f"{type(e).__name__}: {str(e)[:200]}"
        # the scores on the question's Langfuse trace (nothing when tracing is off or the judge failed)
        tracing.score(result["trace_id"], "faithfulness", row.get("faithfulness"))
        generated = row.get("generated_questions") or []
        tracing.score(result["trace_id"], "answer_relevancy", row.get("answer_relevancy"),
                      comment=relevancy_comment(generated),
                      metadata={"similarities": [g["similarity"] for g in generated],
                                "noncommittal": [g["noncommittal"] for g in generated]})
        missing = row.get("missing_from_chunks") or []
        tracing.score(result["trace_id"], "context_recall", row.get("context_recall"),
                      comment="not in the chunks: " + " | ".join(missing) if missing else None,
                      metadata={"n_missing": len(missing)})
        verdicts = row.get("chunk_verdicts") or []
        tracing.score(result["trace_id"], "context_precision", row.get("context_precision"),
                      comment=f"useful chunks, in rank order: {verdicts}" if verdicts else None,
                      metadata={"chunk_verdicts": verdicts})
        for name, value, comment, metadata in correctness_scores(row):
            tracing.score(result["trace_id"], name, value, comment=comment, metadata=metadata)
        row["seconds"] = round(time.perf_counter() - start, 1)
        return row


def summarise(rows: list[dict]) -> dict:
    """Averages over the judged questions, overall and per type. None scores (no claims) are left out."""
    judged = [r for r in rows if "skipped" not in r and "error" not in r]

    def avg(rs, key):
        xs = [r[key] for r in rs if r.get(key) is not None]
        return round(sum(xs) / len(xs), 2) if xs else None

    def block(rs):
        return {"n": len(rs), **{m: avg(rs, m) for m in METRICS}}

    types = sorted({r["type"] for r in judged})
    return {"overall": block(judged), "by_type": {t: block([r for r in judged if r["type"] == t]) for t in types},
            "skipped": sum("skipped" in r for r in rows), "errors": sum("error" in r for r in rows)}


def print_report(report: dict):
    s = report["summary"]
    print(f"\nRAGAS eval  {report['date']}  judge {report['judge']}  mode {report['mode']}  "
          f"({s['overall']['n']} judged, {s['skipped']} skipped, {s['errors']} errors)\n")
    print(f"{'':<14}{'n':>4}{'faithfulness':>15}{'relevancy':>12}{'ctx_recall':>12}{'ctx_precision':>15}"
          f"{'coverage':>10}{'factual':>9}")
    for name, b in [("overall", s["overall"]), *s["by_type"].items()]:
        print(f"{name:<14}{b['n']:>4}{str(b['faithfulness']):>15}{str(b['answer_relevancy']):>12}"
              f"{str(b['context_recall']):>12}{str(b['context_precision']):>15}"
              f"{str(b['reference_coverage']):>10}{str(b['factual_correctness']):>9}")

    rows = report["questions"]
    low = sorted((r for r in rows if r.get("faithfulness") is not None and r["faithfulness"] < LOW_FAITHFULNESS),
                 key=lambda r: r["faithfulness"])
    print(f"\nfaithfulness < {LOW_FAITHFULNESS}: {len(low)}")
    for r in low:
        print(f"  {r['id']}  {r['faithfulness']:.2f}  {r['question'][:60]}")
        for u in r["unsupported"]:
            print(f"        unsupported: {u['claim']}\n          judge: {u['reason']}")

    worst = sorted((r for r in rows if r.get("answer_relevancy") is not None), key=lambda r: r["answer_relevancy"])
    print(f"\nanswer_relevancy, lowest {min(LOWEST_RELEVANCY, len(worst))}: the questions the judge wrote from the answer")
    for r in worst[:LOWEST_RELEVANCY]:
        print(f"  {r['id']}  {r['answer_relevancy']:.2f}  {r['question'][:60]}")
        for g in r.get("generated_questions", []):
            print(f"        {g['similarity']}{' noncommittal' if g['noncommittal'] else ''}  {g['question']}")

    short = [r for r in rows if r.get("context_recall") is not None and r["context_recall"] < 1]
    print(f"\ncontext_recall < 1: {len(short)} (reference facts the chunks don't hold)")
    for r in sorted(short, key=lambda r: r["context_recall"]):
        print(f"  {r['id']}  {r['context_recall']:.2f}  {r['question'][:60]}")
        for m in r["missing_from_chunks"]:
            print(f"        missing: {m}")
    late = [r for r in rows if r.get("context_precision") is not None and r["context_precision"] < 1]
    print(f"\ncontext_precision < 1: {len(late)} (chunk verdicts in rank order, 1 = useful)")
    for r in sorted(late, key=lambda r: r["context_precision"]):
        print(f"  {r['id']}  {r['context_precision']:.2f}  {r['chunk_verdicts']}  {r['question'][:60]}")

    missed = [r for r in rows if r.get("reference_coverage") is not None and r["reference_coverage"] < 1]
    print(f"\nreference_coverage < 1: {len(missed)} (reference facts missing from the answer; "
          f"ctx_recall < 1 too = lost in retrieval, else = dropped by the answer model)")
    for r in sorted(missed, key=lambda r: r["reference_coverage"]):
        ctx_recall = r.get("context_recall")
        print(f"  {r['id']}  coverage {r['reference_coverage']:.2f}  ctx_recall {ctx_recall if ctx_recall is not None else '-'}"
              f"  factual {r.get('factual_correctness')}  answer_correctness {r.get('answer_correctness')}  {r['question'][:50]}")
        for c in r["reference_claims"]:
            if not c["in_answer"]:
                print(f"        missing: {c['claim']}")
    for r in rows:
        if "skipped" in r and r["skipped"] != "no_answer question" or "error" in r:
            print(f"  {r['id']}  {r.get('skipped') or 'ERROR ' + r['error']}")


async def main(args):
    questions, email = load_questions()
    if args.only:
        questions = [q for q in questions if q["id"] in args.only]
    user = await eval_user(email)

    llm = make_judge(args.provider)
    faith, rel = Faithfulness(llm=llm), AnswerRelevancy(llm=llm, embeddings=BgeEmbeddings())
    ctx = (ContextRecall(llm=llm), ContextPrecision(llm=llm))
    # atomicity "high": one fact per claim. The default ("low") kept a whole list as one claim (l01: 9 projects), so one
    # missing item failed the claim and coverage was all-or-nothing (docs/answer_correctness_plan.md §10)
    corr = (FactualCorrectness(llm=llm, atomicity="high"), AnswerCorrectness(llm=llm, embeddings=BgeEmbeddings()))
    qa = QAAgent()
    planner = PlannerAgent() if args.mode == "planner" else None
    sem = asyncio.Semaphore(CONCURRENCY)
    session_id = tracing.run_id("ragas", args.mode)

    rows = await asyncio.gather(*(run_one(q, user, qa, planner, faith, rel, args.top_k, sem, session_id, ctx, corr)
                                  for q in questions))
    report = {"date": date.today().isoformat(), "mode": args.mode, "top_k": args.top_k,
              "judge": judge_model_name(args.provider), "session_id": session_id,
              "summary": summarise(rows), "questions": rows}
    if not args.only:  # a partial run doesn't overwrite the full report
        out = ROOT / "outputs" / "evals" / f"{date.today().isoformat()}__ragas__{args.mode}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
        print(f"saved: {out.relative_to(ROOT)}")
    print_report(report)
    if tracing.tracing_on():
        print(f"\nlangfuse session: {session_id}")
    tracing.flush()  # send the last traces and scores before the script exits

    await qdrant.close()
    await engine.dispose()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["planner", "plain"], default="planner")
    p.add_argument("--provider", default=None, help="judge provider (default: JUDGE_PROVIDER)")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--only", nargs="*", help="question ids, e.g. q04 l01")
    asyncio.run(main(p.parse_args()))
