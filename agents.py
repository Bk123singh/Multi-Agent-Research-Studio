import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from tools import scrape_url, web_search

load_dotenv()

DEFAULT_PRIMARY_MODEL = "gemini-3.5-flash-lite"
DEFAULT_FALLBACK_MODELS = ("gemini-3.8-flash",)


def get_candidate_models() -> tuple[str, ...]:
    """Return an ordered, deduplicated list of Gemini models to try."""
    primary = (os.getenv("GEMINI_MODEL") or DEFAULT_PRIMARY_MODEL).strip()
    raw_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS")
    if raw_fallbacks is not None:
        fallbacks = [m.strip() for m in raw_fallbacks.split(",") if m.strip()]
    else:
        fallbacks = list(DEFAULT_FALLBACK_MODELS)

    ordered: list[str] = []
    for name in [primary, *fallbacks]:
        if name and name not in ordered:
            ordered.append(name)
    return tuple(ordered)


@lru_cache(maxsize=8)
def get_llm(model_name: str | None = None) -> ChatGoogleGenerativeAI:
    """Return a cached Gemini LLM instance after validating GEMINI_API_KEY."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in the environment.")

    resolved_model = (model_name or get_candidate_models()[0]).strip()
    return ChatGoogleGenerativeAI(
        model=resolved_model,
        temperature=0,
        google_api_key=api_key,
        max_retries=2,
        timeout=30,
    )


def build_search_agent(model_name: str | None = None):
    """Build the search agent equipped with web search."""
    return create_agent(model=get_llm(model_name), tools=[web_search])


def build_reader_agent(model_name: str | None = None):
    """Build the reader agent equipped with URL scraping."""
    return create_agent(model=get_llm(model_name), tools=[scrape_url])


# Backwards-compatible alias for existing callers
buil_reader_agent = build_reader_agent


writer_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert research writer. Write clear, structured and insightful reports."),
    (
        "human",
        """Write a detailed research report on the topic below.

Topic: {topic}

Research Gathered:
{research}

Structure the report as:
- Introduction
- Key Findings (minimum 3 well-explained points)
- Conclusion
- Sources (list all URLs found in the research)

Be detailed, factual and professional.""",
    ),
])


critic_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a sharp and constructive research critic. Be honest and specific."),
    (
        "human",
        """Review the research report below and evaluate it strictly.

Report:
{report}

Respond in this exact format:

Score: X/10

Strengths:
- ...
- ...

Areas to Improve:
- ...
- ...

One line verdict:
...""",
    ),
])


def get_writer_chain(model_name: str | None = None):
    """Return the writer LCEL chain."""
    return writer_prompt | get_llm(model_name) | StrOutputParser()


def get_critic_chain(model_name: str | None = None):
    """Return the critic LCEL chain."""
    return critic_prompt | get_llm(model_name) | StrOutputParser()
