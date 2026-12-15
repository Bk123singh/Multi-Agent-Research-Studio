import logging
import random
import time
from typing import Any, Callable, Iterator, TypeVar

from agents import (
    build_reader_agent,
    build_search_agent,
    get_candidate_models,
    get_critic_chain,
    get_writer_chain,
)

logger = logging.getLogger(__name__)

T = TypeVar("T")

MAX_ATTEMPTS_PER_MODEL = 2
BASE_BACKOFF_SECONDS = 1.5

_RETRYABLE_MARKERS = (
    "503",
    "unavailable",
    "high demand",
    "overloaded",
    "429",
    "resource_exhausted",
    "rate limit",
    "500",
    "502",
    "504",
    "timed out",
    "timeout",
)

_MODEL_NOT_FOUND_MARKERS = ("404", "not_found", "no longer available")


def _error_kind(exc: Exception) -> str:
    """Classify an upstream LLM error as 'retryable', 'not_found', or 'fatal'."""
    text = str(exc).lower()
    if any(marker in text for marker in _RETRYABLE_MARKERS):
        return "retryable"
    if any(marker in text for marker in _MODEL_NOT_FOUND_MARKERS):
        return "not_found"
    return "fatal"


def _invoke_with_fallback(step_name: str, runner: Callable[[str], T]) -> T:
    """Execute a pipeline step with retry backoff and fallback across Gemini models."""
    models = get_candidate_models()
    last_exc: Exception | None = None
    saw_capacity_error = False

    for model_name in models:
        for attempt in range(1, MAX_ATTEMPTS_PER_MODEL + 1):
            try:
                return runner(model_name)
            except Exception as exc:
                last_exc = exc
                kind = _error_kind(exc)
                if kind == "fatal":
                    raise
                if kind == "not_found":
                    logger.warning("%s: model %s unavailable (%s); trying fallback", step_name, model_name, exc)
                    break

                saw_capacity_error = True
                logger.warning(
                    "%s: transient error on %s (attempt %d/%d): %s",
                    step_name,
                    model_name,
                    attempt,
                    MAX_ATTEMPTS_PER_MODEL,
                    exc,
                )
                if attempt < MAX_ATTEMPTS_PER_MODEL:
                    delay = BASE_BACKOFF_SECONDS * attempt + random.uniform(0.1, 0.6)
                    time.sleep(delay)

    if saw_capacity_error:
        raise RuntimeError(
            "Gemini is temporarily experiencing high demand (503 UNAVAILABLE). "
            "Retries and fallback models also returned capacity errors — please wait a few seconds and try again."
        ) from last_exc

    assert last_exc is not None
    raise last_exc


def _extract_text(content: Any) -> str:
    """Normalize LangChain message content (str or list of blocks) to plain text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
            elif isinstance(item, str):
                parts.append(item)
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content or "")


def stream_research_pipeline(topic: str) -> Iterator[dict[str, Any]]:
    """Run the 4-stage research workflow and yield progress events after each stage."""
    cleaned_topic = topic.strip()
    if not cleaned_topic:
        raise ValueError("Research topic must not be empty.")

    state: dict[str, str] = {}

    # Step 1: Search Agent
    yield {"event": "step", "step": "search", "status": "running", "message": "Search Agent is finding sources..."}
    logger.info("Step 1 - Search Agent running for topic: %s", cleaned_topic)
    search_result = _invoke_with_fallback(
        "search_agent",
        lambda model_name: build_search_agent(model_name).invoke({
            "messages": [("user", f"Find recent, reliable and detailed information about: {cleaned_topic}")]
        }),
    )
    state["search_results"] = _extract_text(search_result["messages"][-1].content)
    yield {"event": "step", "step": "search", "status": "done", "data": {"search_results": state["search_results"]}}

    # Step 2: Reader Agent
    yield {"event": "step", "step": "reader", "status": "running", "message": "Reader Agent is scraping top sources..."}
    logger.info("Step 2 - Reader Agent running")
    reader_result = _invoke_with_fallback(
        "reader_agent",
        lambda model_name: build_reader_agent(model_name).invoke({
            "messages": [
                (
                    "user",
                    f"Based on the following search results about '{cleaned_topic}', "
                    f"pick the most relevant URL and scrape it for deeper content.\n\n"
                    f"Search Results:\n{state['search_results'][:800]}",
                )
            ]
        }),
    )
    state["scraped_content"] = _extract_text(reader_result["messages"][-1].content)
    yield {"event": "step", "step": "reader", "status": "done", "data": {"scraped_content": state["scraped_content"]}}

    # Step 3: Writer Chain
    yield {"event": "step", "step": "writer", "status": "running", "message": "Writer Chain is drafting the report..."}
    logger.info("Step 3 - Writer Chain running")
    research_combined = (
        f"SEARCH RESULTS:\n{state['search_results']}\n\n"
        f"DETAILED SCRAPED CONTENT:\n{state['scraped_content']}"
    )
    state["report"] = _extract_text(
        _invoke_with_fallback(
            "writer_chain",
            lambda model_name: get_writer_chain(model_name).invoke({
                "topic": cleaned_topic,
                "research": research_combined,
            }),
        )
    )
    yield {"event": "step", "step": "writer", "status": "done", "data": {"report": state["report"]}}

    # Step 4: Critic Chain
    yield {"event": "step", "step": "critic", "status": "running", "message": "Critic Chain is reviewing the report..."}
    logger.info("Step 4 - Critic Chain running")
    state["feedback"] = _extract_text(
        _invoke_with_fallback(
            "critic_chain",
            lambda model_name: get_critic_chain(model_name).invoke({
                "report": state["report"],
            }),
        )
    )
    yield {"event": "step", "step": "critic", "status": "done", "data": {"feedback": state["feedback"]}}

    yield {"event": "complete", "result": {"topic": cleaned_topic, **state}}


def run_research_pipeline(topic: str) -> dict[str, str]:
    """Execute the full research pipeline synchronously and return the final state dict."""
    final_result: dict[str, str] = {}
    for payload in stream_research_pipeline(topic):
        if payload.get("event") == "complete":
            final_result = payload["result"]
    return final_result


if __name__ == "__main__":
    user_topic = input("\nEnter a research topic: ")
    output = run_research_pipeline(user_topic)
    print("\nFinal Report:\n", output.get("report", ""))
    print("\nCritic Feedback:\n", output.get("feedback", ""))
