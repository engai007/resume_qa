"""Langfuse tracing with a fake client (no network): what is traced, and that text stays out unless content is on."""
import asyncio
import json
from contextlib import contextmanager

import openai
import pytest
from langchain_core.messages import HumanMessage

from app.agents import base
from app.agents.planner_agent import PlannerAgent
from app.core import tracing
from app.core.config import settings
from tests.test_llm_retry import FlakyChat, http_error, timeout
from tests.test_qa import ask, setup_resume, use_llm, use_planner

QUESTION = "Who knows Python?"


class FakeObs:
    def __init__(self, name, as_type, parent, fields):
        self.name, self.as_type, self.parent, self.fields = name, as_type, parent, dict(fields)

    def update(self, **kw):
        self.fields.update(kw)
        return self


class FakeLangfuse:
    """Records observations with their parent, like the real client nests them."""

    def __init__(self):
        self.obs, self.stack, self.attributes = [], [], []

    @contextmanager
    def start_as_current_observation(self, *, name, as_type="span", **fields):
        o = FakeObs(name, as_type, self.stack[-1].name if self.stack else None, fields)
        self.obs.append(o)
        self.stack.append(o)
        try:
            yield o
        finally:
            self.stack.pop()

    def get_current_trace_id(self):
        return "trace-1"

    def named(self, name):
        return [o for o in self.obs if o.name == name]

    def everything(self) -> str:
        return json.dumps([o.fields for o in self.obs] + self.attributes, default=str)


@pytest.fixture
def fake_lf(monkeypatch):
    lf = FakeLangfuse()

    @contextmanager
    def fake_propagate(**attrs):
        lf.attributes.append(attrs)
        yield

    monkeypatch.setattr(settings, "langfuse_tracing_enabled", True)
    monkeypatch.setattr(settings, "langfuse_public_key", "pk-test")
    monkeypatch.setattr(settings, "langfuse_secret_key", "sk-test")
    monkeypatch.setattr(settings, "langfuse_capture_content", False)
    monkeypatch.setattr(tracing, "get_langfuse", lambda: lf)
    monkeypatch.setattr(tracing, "propagate_attributes", fake_propagate)
    monkeypatch.setattr(base, "RETRY_WAITS", [0, 0])
    return lf


def test_off_in_tests_and_without_keys(monkeypatch):
    assert not tracing.tracing_on()  # conftest turns it off: .env has real keys
    monkeypatch.setattr(settings, "langfuse_tracing_enabled", True)
    monkeypatch.setattr(settings, "langfuse_public_key", "")
    assert not tracing.tracing_on()
    with tracing.observation("x") as obs:
        assert obs is tracing.NOOP
    assert tracing.current_trace_id() is None


def test_content_only_when_switched_on(monkeypatch):
    monkeypatch.setattr(settings, "langfuse_capture_content", False)
    assert tracing.content("resume text") is None
    monkeypatch.setattr(settings, "langfuse_capture_content", True)
    assert tracing.content("resume text") == "resume text"


def test_qa_ask_is_one_trace_with_planner_and_qa(client, fake_lf):
    headers = setup_resume(client)
    use_planner({"route": "search", "sections": [], "query": "x"})
    use_llm({"found": True, "answer": "Jane Doe knows Python [1].", "sources": [1]})

    r = ask(client, headers, QUESTION)
    assert r.status_code == 200 and "trace_id" not in r.json()  # internal, like "chunks"

    [root] = fake_lf.named("qa.ask")
    assert root.parent is None and root.fields["output"]["found"] is True
    assert {(o.name, o.as_type, o.parent) for o in fake_lf.obs} >= {
        ("planner", "generation", "qa.ask"), ("qa", "generation", "qa.ask")}
    [attrs] = fake_lf.attributes
    assert attrs["trace_name"] == "qa.ask" and attrs["tags"] == ["qa", "planner"]
    assert attrs["user_id"].isdigit()  # our id, never the email

    [gen] = fake_lf.named("qa")
    assert gen.fields["usage_details"].keys() == {"input", "output"}
    assert gen.fields["metadata"] == {"provider": settings.default_provider, "attempt": 1}
    assert gen.fields["version"].startswith("qa/system@")

    # content off: no question, prompt, chunk or answer text anywhere in the trace
    sent = fake_lf.everything()
    assert QUESTION not in sent and "Jane Doe" not in sent and "Python" not in sent


def test_content_on_sends_the_text(client, fake_lf, monkeypatch):
    monkeypatch.setattr(settings, "langfuse_capture_content", True)
    headers = setup_resume(client)
    use_llm({"found": True, "answer": "Jane Doe knows Python [1].", "sources": [1]})
    ask(client, headers, QUESTION)
    [root] = fake_lf.named("qa.ask")
    assert root.fields["input"] == {"question": QUESTION}
    assert root.fields["output"]["answer"] == "Jane Doe knows Python [1]."
    assert fake_lf.named("qa")[0].fields["input"][-1]["content"].startswith(f"Question: {QUESTION}")


def test_failed_try_is_an_error_generation_without_the_message(fake_lf):
    secret = "resume text echoed by the provider"
    chat = FlakyChat(http_error(503, secret))
    asyncio.run(PlannerAgent(chat=chat).call_llm([HumanMessage(content="hi")]))

    first, second = fake_lf.named("planner")
    assert first.fields["level"] == "ERROR" and first.fields["status_message"] == "InternalServerError 503"
    assert second.fields.get("level") is None and second.fields["metadata"]["attempt"] == 2
    assert secret not in fake_lf.everything()


def test_an_exception_keeps_its_type_only_and_is_raised(fake_lf):
    with pytest.raises(openai.APITimeoutError):
        with tracing.trace_request("qa.ask"):
            raise timeout()
    [root] = fake_lf.named("qa.ask")
    assert root.fields["status_message"] == "APITimeoutError"
