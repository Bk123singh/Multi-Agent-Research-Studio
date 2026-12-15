import os
from functools import lru_cache

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI

from tools import scrape_url, web_search

load_dotenv()


@lru_cache(maxsize=1)
def get_llm() -> ChatGoogleGenerativeAI:
    """Return a cached Gemini LLM instance after validating GEMINI_API_KEY."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set in the environment.")
    model_name = os.getenv("GEMINI_MODEL") or "gemini-3.5-flash-lite"
    return ChatGoogleGenerativeAI(
        model=model_name,
        temperature=0,
        google_api_key=api_key,
    )


def build_search_agent():
    """Build the search agent equipped with web search."""
    return create_agent(model=get_llm(), tools=[web_search])


def build_reader_agent():
    """Build the reader agent equipped with URL scraping."""
    return create_agent(model=get_llm(), tools=[scrape_url])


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


def get_writer_chain():
    """Return the writer LCEL chain."""
    return writer_prompt | get_llm() | StrOutputParser()


def get_critic_chain():
    """Return the critic LCEL chain."""
    return critic_prompt | get_llm() | StrOutputParser()
