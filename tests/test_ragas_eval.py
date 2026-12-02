"""RAGAS eval plumbing, no network: samples, markers, adapter, report math. Made-up data."""
import asyncio
from types import SimpleNamespace

from ragas.metrics.collections import (AnswerCorrectness, AnswerRelevancy, ContextPrecision, ContextRecall,
                                       FactualCorrectness, Faithfulness)
from ragas.metrics.collections.answer_correctness.util import CorrectnessClassifierPrompt, StatementGeneratorPrompt
from ragas.metrics.collections.answer_relevancy.util import AnswerRelevancePrompt
from ragas.metrics.collections.context_precision.util import ContextPrecisionPrompt
from ragas.metrics.collections.context_recall.util import ContextRecallPrompt
from ragas.metrics.collections.factual_correctness.util import ClaimDecompositionPrompt, NLIStatementPrompt

from evals import ragas_adapters, ragas_eval
from evals.answer_eval import list_reference
from evals.ragas_eval import (answer_correctness, context_precision, context_recall, correctness_scores,
                              factual_correctness, judge_context, relevancy, relevancy_comment, strip_markers,
                              summarise, to_sample)

CHUNKS = [
    {"candidate_name": "Asha Rao", "document_hash": "ab12cd34", "text": "Moved order events to RabbitMQ consumers."},
    {"candidate_name": None, "document_hash": "ef56ab78", "text": "Skills: Python, SQL"},
]
ANSWERABLE = {"id": "q04", "kind": "answerable", "type": "skill", "question": "Who has worked with RabbitMQ?"}


def result(found=True, answer="Asha Rao moved order events to RabbitMQ [1].", chunks=CHUNKS):
    return {"found": found, "answer": answer, "chunks": chunks, "sources": [{"n": 1}], "plan": None}


def test_sample_holds_every_chunk_the_model_saw_with_its_header():
    sample, skipped = to_sample(ANSWERABLE, result())
    assert skipped is None
    # both chunks, although only [1] was cited: a claim can come from an uncited chunk
    assert sample["retrieved_contexts"] == [
        "[1] candidate: Asha Rao | resume: ab12cd\nMoved order events to RabbitMQ consumers.",
        "[2] candidate: unknown | resume: ef56ab\nSkills: Python, SQL",
    ]
    assert sample["response"] == "Asha Rao moved order events to RabbitMQ."
    assert sample["user_input"] == ANSWERABLE["question"]


def test_nothing_to_judge_is_skipped():
    assert to_sample({**ANSWERABLE, "kind": "no_answer"}, result()) == (None, "no_answer question")
    assert to_sample(ANSWERABLE, result(found=False)) == (None, "answer not found")


def test_strip_markers():
    assert strip_markers("Python [1], SQL [2, 3] and Go [4][5].") == "Python, SQL and Go."
    assert strip_markers("No markers here.") == "No markers here."


def test_summary_averages_only_judged_questions():
    rows = [
        {"type": "skill", "faithfulness": 1.0, "answer_relevancy": 0.8},
        {"type": "skill", "faithfulness": 0.5, "answer_relevancy": 0.6},
        {"type": "list", "faithfulness": None, "answer_relevancy": 0.7},  # no claims: not in the faithfulness avg
        {"type": "list", "skipped": "answer not found"},
        {"type": "list", "error": "APITimeoutError"},
    ]
    s = summarise(rows)
    no_ctx = {"context_recall": None, "context_precision": None,  # none of these rows has a reference
              "reference_coverage": None, "factual_correctness": None, "answer_correctness": None}
    assert s["overall"] == {"n": 3, "faithfulness": 0.75, "answer_relevancy": 0.7, **no_ctx}
    assert s["by_type"]["skill"] == {"n": 2, "faithfulness": 0.75, "answer_relevancy": 0.7, **no_ctx}
    assert s["skipped"] == 1 and s["errors"] == 1


def test_bge_adapter_uses_our_embeddings_without_the_query_prefix(monkeypatch):
    sent = []

    async def fake_embed(texts):
        sent.append(texts)
        return [[float(len(t))] for t in texts]

    monkeypatch.setattr(ragas_adapters, "embed_texts", fake_embed)
    emb = ragas_adapters.BgeEmbeddings()
    assert asyncio.run(emb.aembed_text("who?")) == [4.0]
    assert asyncio.run(emb.aembed_texts(["a", "bb"])) == [[1.0], [2.0]]
    assert sent == [["who?"], ["a", "bb"]]  # one request for many texts, no "Represent this sentence..." prefix


def test_judge_name_goes_through_the_router():
    assert ragas_adapters.judge_model_name() == "openai/gpt-oss-120b:cerebras"
    assert ragas_adapters.judge_model_name("groq") == "openai/gpt-oss-120b:groq"


def test_ragas_still_has_the_faithfulness_steps_we_call():
    """The eval calls these private steps to keep per-claim verdicts; an upgrade that renames them fails here."""
    assert all(hasattr(Faithfulness, m) for m in ("_create_statements", "_create_verdicts"))
    assert ragas_eval.LOW_FAITHFULNESS == 0.9


class FakeJudge:
    """Writes the given questions in turn, like the judge LLM writing one question per call."""

    def __init__(self, written):
        self.written, self.calls = written, 0

    async def agenerate(self, prompt, model):
        q, noncommittal = self.written[self.calls % len(self.written)]
        self.calls += 1
        return model(question=q, noncommittal=noncommittal)


class FakeEmbeddings:
    """2-number vectors, so the similarities are easy to work out by hand."""
    VECTORS = {"Who knows Python?": [1.0, 0.0], "Who knows Python well?": [0.8, 0.6], "What is Asha's name?": [0.0, 1.0]}

    async def aembed_text(self, text):
        return self.VECTORS[text]

    async def aembed_texts(self, texts):
        return [self.VECTORS[t] for t in texts]


def fake_relevancy(written):
    return SimpleNamespace(llm=FakeJudge(written), embeddings=FakeEmbeddings(), strictness=3,
                           prompt=AnswerRelevancePrompt())


def test_relevancy_keeps_the_written_questions_and_matches_ragas():
    written = [("Who knows Python?", 0), ("Who knows Python well?", 0), ("What is Asha's name?", 0)]
    score, generated = asyncio.run(relevancy("Who knows Python?", "Asha knows Python.", fake_relevancy(written)))
    assert generated == [{"question": "Who knows Python?", "similarity": 1.0, "noncommittal": False},
                         {"question": "Who knows Python well?", "similarity": 0.8, "noncommittal": False},
                         {"question": "What is Asha's name?", "similarity": 0.0, "noncommittal": False}]
    assert round(score, 4) == 0.6
    # the same steps as RAGAS itself: an upgrade that changes how ascore scores fails here
    theirs = asyncio.run(AnswerRelevancy.ascore(fake_relevancy(written), user_input="Who knows Python?",
                                                response="Asha knows Python."))
    assert round(theirs.value, 4) == round(score, 4)


def test_relevancy_is_zero_when_every_written_question_is_noncommittal():
    written = [("Who knows Python?", 1), ("Who knows Python well?", 1), ("What is Asha's name?", 1)]
    score, generated = asyncio.run(relevancy("Who knows Python?", "Not sure.", fake_relevancy(written)))
    assert score == 0.0 and all(g["noncommittal"] for g in generated)


def test_relevancy_comment_lists_each_written_question():
    generated = [{"question": "Who knows Python?", "similarity": 0.91, "noncommittal": False},
                 {"question": "What is this?", "similarity": 0.2, "noncommittal": True}]
    assert relevancy_comment(generated) == "0.91 Who knows Python? | 0.2 noncommittal What is this?"


class FakeReplies:
    """Returns the given replies in turn, built into the output model the metric asks for."""

    def __init__(self, replies):
        self.replies, self.calls = replies, 0

    async def agenerate(self, prompt, model):
        reply = self.replies[self.calls]
        self.calls += 1
        return model(**reply)


SAMPLE = {"user_input": "Who has worked with RabbitMQ?", "response": "Asha used RabbitMQ.",
          "reference": "Asha used RabbitMQ at Edge. Asha migrated ZMQ to RabbitMQ.",
          "retrieved_contexts": ["[1] chunk one", "[2] chunk two", "[3] chunk three"]}


def fake_recall(attributed):
    reply = {"classifications": [{"statement": f"statement {i}", "reason": "r", "attributed": a}
                                 for i, a in enumerate(attributed, start=1)]}
    return SimpleNamespace(llm=FakeReplies([reply]), prompt=ContextRecallPrompt())


def fake_precision(verdicts):
    metric = SimpleNamespace(llm=FakeReplies([{"reason": "r", "verdict": v} for v in verdicts]),
                             prompt=ContextPrecisionPrompt())
    metric._calculate_average_precision = lambda vs: ContextPrecision._calculate_average_precision(metric, vs)
    return metric


def test_context_recall_keeps_the_missing_statements_and_matches_ragas():
    score, missing = asyncio.run(context_recall(SAMPLE, fake_recall([1, 0])))
    assert score == 0.5 and missing == ["statement 2"]
    theirs = asyncio.run(ContextRecall.ascore(fake_recall([1, 0]), user_input=SAMPLE["user_input"],
                                              retrieved_contexts=SAMPLE["retrieved_contexts"],
                                              reference=SAMPLE["reference"]))
    assert theirs.value == score


def test_context_precision_keeps_each_chunk_verdict_and_matches_ragas():
    score, verdicts = asyncio.run(context_precision(SAMPLE, fake_precision([0, 1, 1])))
    assert verdicts == [0, 1, 1]
    assert round(score, 4) == round((1 / 2 + 2 / 3) / 2, 4)  # useful chunks at ranks 2 and 3, not first
    theirs = asyncio.run(ContextPrecision.ascore(fake_precision([0, 1, 1]), user_input=SAMPLE["user_input"],
                                                 reference=SAMPLE["reference"],
                                                 retrieved_contexts=SAMPLE["retrieved_contexts"]))
    assert round(theirs.value, 4) == round(score, 4)


def test_judge_context_reports_both():
    row = asyncio.run(judge_context(SAMPLE, fake_recall([1, 1]), fake_precision([1, 1, 0])))
    assert row == {"context_recall": 1.0, "missing_from_chunks": [], "context_precision": 1.0,
                   "chunk_verdicts": [1, 1, 0]}


def test_every_answerable_golden_question_has_a_reference():
    questions, _ = ragas_eval.load_questions()
    answerable = [q for q in questions if q["kind"] == "answerable"]
    assert answerable and all(q["reference"] for q in answerable)


class FakeJudgeByModel:
    """Replies per output model, in order: {"ClaimDecompositionOutput": [reply, reply], ...}."""

    def __init__(self, replies):
        self.replies = {k: list(v) for k, v in replies.items()}

    async def agenerate(self, prompt, model):
        return model(**self.replies[model.__name__].pop(0))


CHAT_REFERENCE = "Yogesh built a real-time chat system with WebSockets at Tradeindia, and built AELMS."
CHAT_ANSWER = "Yogesh built a chat system. It was real-time. It used WebSockets. It was at Tradeindia."
CHAT = {"user_input": "What did the candidate do at Tradeindia?", "response": CHAT_ANSWER, "reference": CHAT_REFERENCE,
        "retrieved_contexts": []}


def chat_factual_replies():
    """The example in docs/answer_correctness_plan.md §3: 4 answer claims, all in the reference; 2 reference
    claims, AELMS missing from the answer."""
    answer_claims = ["Yogesh built a chat system.", "It was real-time.", "It used WebSockets.", "It was at Tradeindia."]
    reference_claims = ["Yogesh built a real-time chat system with WebSockets at Tradeindia.", "Yogesh built AELMS."]
    reference_verdicts = {"statements": [{"statement": reference_claims[0], "reason": "r", "verdict": 1},
                                         {"statement": reference_claims[1], "reason": "r", "verdict": 0}]}
    return {"ClaimDecompositionOutput": [{"claims": answer_claims}, {"claims": reference_claims}],
            "NLIStatementOutput": [
                {"statements": [{"statement": c, "reason": "r", "verdict": 1} for c in answer_claims]},
                reference_verdicts,  # against the answer alone (RAGAS F1)
                reference_verdicts]}  # against question + answer (coverage): same here


def fake_factual(replies=None):
    """FactualCorrectness with a fake judge. Its __init__ only accepts a real instructor LLM, so the attributes it
    sets are set here (mode f1, the default)."""
    m = FactualCorrectness.__new__(FactualCorrectness)
    m.llm, m.mode, m.beta, m.atomicity, m.coverage = (FakeJudgeByModel(replies or chat_factual_replies()), "f1", 1.0,
                                                      "low", "low")
    m.prompt, m.nli_prompt = ClaimDecompositionPrompt(), NLIStatementPrompt()
    return m


def test_factual_correctness_matches_ragas_and_coverage_counts_only_the_reference():
    row = asyncio.run(factual_correctness(CHAT, fake_factual()))
    theirs = asyncio.run(FactualCorrectness.ascore(fake_factual(), response=CHAT_ANSWER, reference=CHAT_REFERENCE))
    # RAGAS: TP 4 (answer claims), FN 1 (reference claims) -> recall 0.8, F1 0.89. The answer still missed AELMS:
    assert row["factual_correctness"] == round(theirs.value, 2) == 0.89
    assert row["reference_coverage"] == 0.5
    assert [c["claim"] for c in row["reference_claims"] if not c["in_answer"]] == ["Yogesh built AELMS."]
    assert all(c["in_reference"] for c in row["answer_claims"])


def test_coverage_reads_the_question_but_factual_correctness_does_not():
    """q21: the answer "Yogesh" supports "Yogesh is based in Delhi." only next to "Who is based in Delhi?"."""
    claim = "Yogesh is based in Delhi."
    replies = {"ClaimDecompositionOutput": [{"claims": ["Yogesh."]}, {"claims": [claim]}],
               "NLIStatementOutput": [{"statements": [{"statement": "Yogesh.", "reason": "r", "verdict": 0}]},
                                      {"statements": [{"statement": claim, "reason": "r", "verdict": 0}]},
                                      {"statements": [{"statement": claim, "reason": "r", "verdict": 1}]}]}
    judge = fake_factual(replies)
    sample = {"user_input": "Who is based in Delhi?", "response": "Yogesh", "reference": claim}
    row = asyncio.run(factual_correctness(sample, judge))

    assert row["reference_coverage"] == 1.0 and row["factual_correctness"] == 0.0
    assert row["reference_claims"] == [{"claim": claim, "in_answer": True, "in_answer_alone": False}]


class FakeTextEmbeddings:
    async def aembed_text(self, text):
        return {CHAT_ANSWER: [1.0, 0.0], CHAT_REFERENCE: [0.6, 0.8]}[text]


def fake_answer_correctness():
    replies = {"StatementGeneratorOutput": [{"statements": ["Yogesh built a chat system.", "It used WebSockets."]},
                                            {"statements": ["Yogesh built a chat system.", "Yogesh built AELMS."]}],
               "ClassificationWithReason": [{"TP": [{"statement": "Yogesh built a chat system.", "reason": "r"}],
                                             "FP": [{"statement": "It used WebSockets.", "reason": "r"}],
                                             "FN": [{"statement": "Yogesh built AELMS.", "reason": "r"}]}]}
    m = AnswerCorrectness.__new__(AnswerCorrectness)
    m.llm, m.embeddings, m.weights, m.beta = FakeJudgeByModel(replies), FakeTextEmbeddings(), [0.75, 0.25], 1.0
    m.statement_generator_prompt, m.correctness_classifier_prompt = StatementGeneratorPrompt(), CorrectnessClassifierPrompt()
    return m


def test_answer_correctness_matches_ragas_and_keeps_tp_fp_fn():
    row = asyncio.run(answer_correctness(CHAT, fake_answer_correctness()))
    theirs = asyncio.run(AnswerCorrectness.ascore(fake_answer_correctness(), user_input=CHAT["user_input"],
                                                  response=CHAT_ANSWER, reference=CHAT_REFERENCE))
    # factuality: TP 1, FP 1, FN 1 -> F1 0.5; similarity: cosine([1, 0], [0.6, 0.8]) = 0.6
    assert row["answer_correctness"] == round(theirs.value, 2) == round(0.75 * 0.5 + 0.25 * 0.6, 2)
    assert row["answer_correctness_details"] == {"tp": ["Yogesh built a chat system."], "fp": ["It used WebSockets."],
                                                 "fn": ["Yogesh built AELMS."], "factuality": 0.5, "similarity": 0.6}


def test_correctness_scores_for_langfuse():
    row = {**asyncio.run(factual_correctness(CHAT, fake_factual())),
           **asyncio.run(answer_correctness(CHAT, fake_answer_correctness()))}
    scores = {name: (value, comment, metadata) for name, value, comment, metadata in correctness_scores(row)}
    assert scores["reference_coverage"] == (0.5, "missing from the answer: Yogesh built AELMS.",
                                            {"n_reference_claims": 2, "n_missing": 1})
    assert scores["factual_correctness"] == (0.89, "missing from the answer: Yogesh built AELMS.",
                                             {"tp": 4, "fp": 0, "fn": 1})
    assert scores["answer_correctness"][1] == ("TP: Yogesh built a chat system. || FP: It used WebSockets. "
                                               "|| FN: Yogesh built AELMS.")
    # a question without a reference: no values, so tracing.score skips all three
    assert [value for _, value, _, _ in correctness_scores({})] == [None, None, None]


def test_list_questions_get_a_reference_from_their_items():
    questions, _ = ragas_eval.load_questions()
    lists = [q for q in questions if q["kind"] == "list"]
    assert lists and all(q["reference"] for q in lists)
    assert list_reference("What is the total experience?", [["6 years 4 months", "6 years and 4 months"]]) == \
        "What is the total experience: 6 years 4 months."
    assert list_reference("List all projects", ["Alpha Zulu", "QC"]) == "List all projects: Alpha Zulu, QC."
