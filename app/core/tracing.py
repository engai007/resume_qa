"""Langfuse tracing: one trace per request, a tree of its steps. See docs/langfuse_plan.md.

    with trace_request("qa.ask", user, tags=["qa"], input=content({"question": q})) as root:
        with observation("retrieve", as_type="retriever") as span:
            span.update(output={"n_chunks": 5})
        root.update(output={"found": True})

Rules:
- Off when the keys are missing or LANGFUSE_TRACING_ENABLED=false: every helper then does nothing (tests, CI, a
  fresh clone send nothing).
- Text (questions, prompts, chunks, answers) only through `content(...)`: None unless LANGFUSE_CAPTURE_CONTENT=true.
  Resumes are personal data and Langfuse Cloud is a third party.
- User = our numeric id, never the email.
- Tracing never breaks a request: the SDK exports in a background thread; a failed export is only logged.
"""
import logging
from contextlib import contextmanager
from datetime import datetime
from functools import cache

from langfuse import Langfuse, propagate_attributes

from app.core.config import settings

logger = logging.getLogger(__name__)


def tracing_on() -> bool:
    return bool(settings.langfuse_tracing_enabled and settings.langfuse_public_key and settings.langfuse_secret_key)


@cache
def get_langfuse() -> Langfuse:
    """One client for the process (keys from settings, not os.environ: .env is read by pydantic-settings)."""
    return Langfuse(public_key=settings.langfuse_public_key, secret_key=settings.langfuse_secret_key,
                    base_url=settings.langfuse_base_url, environment=settings.langfuse_environment,
                    sample_rate=settings.langfuse_sample_rate)


def content(value):
    """The value when content capture is on, else None (the step is still traced, without the text)."""
    return value if settings.langfuse_capture_content else None


class NoOp:
    """Stands in for a span when tracing is off: update() / score_trace() accept anything and do nothing."""

    def update(self, **kwargs):
        return self

    def score_trace(self, **kwargs):
        pass


NOOP = NoOp()


def mark_error(obs, e: Exception) -> Exception:
    """Record only the error's type. It's raised again after the span is closed: an exception passing through a
    span would be recorded with its message, and a message can echo the request (resume text)."""
    obs.update(level="ERROR", status_message=type(e).__name__)
    return e


@contextmanager
def observation(name: str, as_type: str = "span", **fields):
    """A child step of the current trace (or a new trace if there is none).
    as_type: span, generation, retriever, embedding, ..."""
    if not tracing_on():
        yield NOOP
        return
    error = None
    with get_langfuse().start_as_current_observation(name=name, as_type=as_type, **fields) as obs:
        try:
            yield obs
        except Exception as e:
            error = mark_error(obs, e)
    if error is not None:
        raise error


@contextmanager
def trace_request(name: str, user=None, tags: list[str] | None = None, session_id: str | None = None, **fields):
    """The root step of a request. user_id, tags and session_id are set on it and every step inside."""
    if not tracing_on():
        yield NOOP
        return
    user_id = str(user.id) if user is not None else None
    error = None
    with get_langfuse().start_as_current_observation(name=name, as_type="span", **fields) as root:
        with propagate_attributes(trace_name=name, user_id=user_id, tags=tags, session_id=session_id):
            try:
                yield root
            except Exception as e:
                error = mark_error(root, e)
    if error is not None:
        raise error


def current_trace_id() -> str | None:
    return get_langfuse().get_current_trace_id() if tracing_on() else None


def score(trace_id: str | None, name: str, value: float | None, comment: str | None = None,
          metadata: dict | None = None) -> None:
    """Put a number on a trace (the evals: faithfulness, answer_relevancy). Skipped when off or nothing to put.
    comment is text (goes through content()); metadata should hold numbers only."""
    if tracing_on() and trace_id and value is not None:
        get_langfuse().create_score(trace_id=trace_id, name=name, value=value, data_type="NUMERIC",
                                    comment=content(comment), metadata=metadata)


def run_id(eval_name: str, mode: str) -> str:
    """One Langfuse session per eval run, e.g. "ragas-2026-12-01T10:30-planner": every question of the run
    groups under it, and two runs on the same day stay apart (before / after a prompt change)."""
    return f"{eval_name}-{datetime.now().isoformat(timespec='minutes')}-{mode}"


def check_connection() -> None:
    """At startup: say once whether traces will arrive. Never fails the app."""
    if not tracing_on():
        logger.info("langfuse tracing off (no keys or LANGFUSE_TRACING_ENABLED=false)")
        return
    try:
        ok = get_langfuse().auth_check()
    except Exception as e:
        logger.warning("langfuse unreachable, traces may be lost: %s", type(e).__name__)
        return
    logger.info("langfuse tracing on (content %s)", "on" if settings.langfuse_capture_content else "off")
    if not ok:
        logger.warning("langfuse keys rejected")


def flush() -> None:
    """Send what's buffered (app shutdown, end of an eval script)."""
    if tracing_on():
        get_langfuse().flush()
