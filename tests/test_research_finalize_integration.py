"""Live test of the web research final answer against the real model router.

Credentials and the model name come from ``.env`` (``ROUTER_*``,
``RESEARCH_INFER_MODEL``). The test skips when the router is not configured, and is
deselected by default: run it with ``pytest -m integration``.

The agent makes one parse attempt. ``invoke_structured`` re-prompts after an unusable
reply and then falls back to a plain-text answer, which hides a model that ignores the
structured format on its first try. The plain-text fallback returns an empty
``explanation``, so a non-empty ``explanation`` proves that the structured reply worked.
"""

from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, cast

import httpx
import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage

from mcps.common.ai_models import create_chat_model
from mcps.config import ResearchLimits, ServerConfig, create_config
from mcps.research.deep_research import ResearchAgent
from mcps.research.research_config import ResearchConfig

pytestmark = [pytest.mark.integration, pytest.mark.real_env]


@dataclass(frozen=True)
class FinalizeCase:
    """A question with the page text that the agent fetched for it."""

    question: str
    page_url: str
    page_text: str


CASES: dict[str, FinalizeCase] = {
    "page-answers-question": FinalizeCase(
        question="Which license does the PyMuPDF4LLM library use?",
        page_url="https://pymupdf.readthedocs.io/en/latest/pymupdf4llm/",
        page_text=(
            "PyMuPDF4LLM extracts PDF content as Markdown for LLM and RAG use. "
            "The library is open source and is licensed under the AGPL-3.0."
        ),
    ),
    "page-does-not-answer": FinalizeCase(
        question="What is the maximum batch size of the Voyage reranker?",
        page_url="https://example.com/chunking-guide",
        page_text=(
            "Chunking splits long documents into smaller passages before "
            "embedding. Typical chunk sizes are 256 to 1024 tokens."
        ),
    ),
    "page-with-numbers-and-two-parts": FinalizeCase(
        question=(
            "How many seconds did Docling and PyMuPDF4LLM need for a 10 page PDF, "
            "and which one handled tables better?"
        ),
        page_url="https://example.com/pdf-to-markdown-benchmark",
        page_text=(
            "Processing time for a 9-page PDF: PyPDF 461 ms, PyMuPDF4LLM 5.4 s, "
            "Docling 38.1 s. Docling extracts tables much better, because it "
            "includes a model for table structure recognition. PyMuPDF4LLM did "
            "not parse the table example correctly."
        ),
    ),
}


@pytest.fixture(scope="module")
def server_config() -> ServerConfig:
    config = create_config()
    if not (config.router.api_base and config.router.api_key):
        pytest.skip("ROUTER_API_BASE / ROUTER_API_KEY are not set in .env")
    if not config.research.infer_model:
        pytest.skip("RESEARCH_INFER_MODEL is not set in .env")
    return config


@pytest.fixture
async def small_model(server_config: ServerConfig) -> AsyncIterator[BaseChatModel]:
    async with httpx.AsyncClient(
        timeout=server_config.router.request_timeout_seconds
    ) as http_client:
        yield create_chat_model(
            server_config.research.infer_model, server_config.router, http_client
        )


async def _unused_search(_query: str) -> list:
    return []


async def _unused_fetch(_url: str, _query: str | None = None, /) -> Any:
    return None


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
async def test_final_answer_is_a_structured_reply_on_first_attempt(
    small_model: BaseChatModel, case: FinalizeCase
) -> None:
    agent = ResearchAgent(
        ResearchConfig(
            fast=small_model,
            small=small_model,
            search=_unused_search,
            fetch=_unused_fetch,
        ),
        limits=ResearchLimits(max_parse_attempts=1),
    )
    conversation = HumanMessage(
        f"QUESTION: {case.question}\n\n"
        f"Fetched pages:\n[{case.page_url}]\n{case.page_text}"
    )

    result = await agent.finalize_answer(cast(Any, {"messages": [conversation]}), {})

    assert result["answer"].strip(), "the answer must not be empty"
    assert result["explanation"].strip(), (
        "an empty explanation means the structured reply failed and the agent "
        "fell back to a plain-text answer"
    )
