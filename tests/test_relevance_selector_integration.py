"""Live tests of relevance selection against the real model router.

Credentials and model names come from ``.env`` (``ROUTER_*``, ``RAG_INFER_MODEL``,
``RESEARCH_FAST_MODEL``). The tests skip when the router is not configured, and are
deselected by default: run them with ``pytest -m integration``.

Every call uses ``attempts=1``. ``invoke_structured`` re-prompts after an unusable
reply, which hides a model that ignores the reply format on its first try. Here the
first reply must already be a valid selection.
"""

import random
from collections.abc import AsyncIterator
from dataclasses import dataclass, field

import httpx
import pytest

from mcps.common.ai_models import create_chat_model
from mcps.common.selection import Candidate, LlmSelector
from mcps.config import ServerConfig, create_config
from mcps.rag.interfaces import Chunk
from mcps.rag.reranking import RERANK_INSTRUCTIONS, SelectorReranker
from mcps.research.deep_research import _TRIAGE_INSTRUCTIONS

pytestmark = [pytest.mark.integration, pytest.mark.real_env]

# (settings section, field): the models that vault search and web triage really use.
MODEL_SOURCES: list[tuple[str, str]] = [
    ("rag", "infer_model"),
    ("research", "fast_model"),
]

# (title, content) of vault notes. Notes 1 and 3 answer CHUNKING_QUERY.
CHUNKING_QUERY = "how to split a markdown note into chunks for retrieval"
CHUNKING_NOTES: list[tuple[str, str]] = [
    ("Sourdough starter", "Feed the starter daily with equal parts flour and water."),
    (
        "Text chunking strategies",
        "Split documents into semantic chunks by headers, with overlap, "
        "before embedding them for RAG retrieval.",
    ),
    ("Marathon training plan", "Week 5: long run of 28 km at an easy pace."),
    (
        "Markdown header chunker",
        "Split a markdown file by H2 headings, so each section becomes "
        "one retrievable chunk.",
    ),
    ("Tax return checklist", "Collect invoices and bank statements before filing."),
    ("Houseplant care", "Water the monstera when the top soil is dry."),
]
CHUNKING_RELEVANT = {1, 3}

OFF_TOPIC_SUBJECTS = [
    "sourdough baking",
    "marathon training",
    "tax filing",
    "houseplant care",
    "chess openings",
    "guitar chords",
    "car maintenance",
    "travel in Portugal",
    "knitting patterns",
    "personal budgeting",
]


@dataclass(frozen=True)
class SelectionCase:
    """One query, its candidates, and the positions a sensible model must favor."""

    query: str
    candidates: list[str]
    instructions: str
    # Candidates that clearly answer the query. Empty when nothing does.
    relevant: set[int] = field(default_factory=set)
    limit: int | None = None
    # Candidates that must all be selected.
    required: set[int] = field(default_factory=set)
    # Fewest selected candidates that a recall-favoring model returns.
    min_selected: int = 1


def _note_text(title: str, content: str) -> str:
    return f"Title: {title}\nContent:\n{content}"


def _filler_note(index: int) -> str:
    subject = OFF_TOPIC_SUBJECTS[index % len(OFF_TOPIC_SUBJECTS)]
    return _note_text(
        f"{subject.title()} notes {index}",
        f"Personal notes about {subject}, entry number {index}.",
    )


def _large_pool_case() -> SelectionCase:
    """30 candidates, as in a real vault search, with two relevant ones inside."""
    candidates = [_filler_note(index) for index in range(30)]
    candidates[7] = _note_text(
        "Photosynthesis light reactions",
        "Chlorophyll absorbs photons in the thylakoid membrane. Water is split, "
        "oxygen is released, and ATP and NADPH are produced.",
    )
    candidates[21] = _note_text(
        "Z-scheme of electron transport",
        "Photosystem II and photosystem I pass electrons along the transport "
        "chain during the light-dependent reactions of photosynthesis.",
    )
    return SelectionCase(
        query="photosynthesis light-dependent reactions",
        candidates=candidates,
        instructions=RERANK_INSTRUCTIONS,
        relevant={7, 21},
    )


RAG_QUERY = "retrieval augmented generation reranking"
RAG_ANSWERS = [
    "Cross-encoder rerankers score each query passage pair to reorder retrieved "
    "chunks in RAG.",
    "LLM listwise reranking asks a model to order retrieved passages before "
    "generation.",
    "A two-stage RAG pipeline retrieves candidates cheaply and then reranks them "
    "with a stronger model.",
]
RAG_BACKGROUND = [
    "Chunking strategies split documents into passages before embedding them for RAG.",
    "Vector databases store embeddings and answer similarity queries for RAG systems.",
    "HyDE generates a hypothetical document to improve the retrieval step in RAG.",
    "BM25 is a lexical ranking function used for keyword search in hybrid retrieval.",
    "Embedding models turn text into vectors that retrieval systems compare.",
    "Prompt templates insert retrieved context into the question sent to the LLM.",
    "Evaluating RAG answers with faithfulness and context recall metrics.",
    "Agents can call a retrieval tool several times while answering a question.",
]


def _tiered_case() -> SelectionCase:
    """Answers, related background, and unrelated notes in a fixed shuffled order.

    This is a sanity check, not a recall benchmark. Selection counts change with the
    candidate order and the model, so a strict count would make the test flaky. It
    checks that every answer is kept among related distractors, and that at least
    one background note is kept. The order is one that gave small selections in
    manual trials.
    """
    kinds = (
        [("answer", text) for text in RAG_ANSWERS]
        + [("background", text) for text in RAG_BACKGROUND]
        + [
            (
                "unrelated",
                f"Notes about {OFF_TOPIC_SUBJECTS[index % 10]}, entry {index}.",
            )
            for index in range(19)
        ]
    )
    random.Random(6).shuffle(kinds)
    answers = {position for position, (kind, _) in enumerate(kinds) if kind == "answer"}
    return SelectionCase(
        query=RAG_QUERY,
        candidates=[
            _note_text(f"Note {position}", text)
            for position, (_, text) in enumerate(kinds)
        ],
        instructions=RERANK_INSTRUCTIONS,
        relevant=answers,
        required=answers,
        min_selected=len(answers) + 1,
    )


CASES: dict[str, SelectionCase] = {
    "vault-notes": SelectionCase(
        query=CHUNKING_QUERY,
        candidates=[_note_text(title, content) for title, content in CHUNKING_NOTES],
        instructions=RERANK_INSTRUCTIONS,
        relevant=CHUNKING_RELEVANT,
    ),
    "vault-notes-limit-1": SelectionCase(
        query=CHUNKING_QUERY,
        candidates=[_note_text(title, content) for title, content in CHUNKING_NOTES],
        instructions=RERANK_INSTRUCTIONS,
        relevant=CHUNKING_RELEVANT,
        limit=1,
    ),
    "vault-large-pool": _large_pool_case(),
    "vault-answers-and-related-background": _tiered_case(),
    "web-triage": SelectionCase(
        query=(
            "Question: What changed in Python 3.13 free-threaded mode?\n"
            "KNOWLEDGE GAP: performance impact on single-threaded code"
        ),
        candidates=[
            "https://docs.python.org/3.13/whatsnew/3.13.html\n"
            "What's New In Python 3.13\n"
            "Summary of the release: experimental free-threaded build, JIT compiler.",
            "https://example.com/best-pizza\n"
            "Best pizza in town\n"
            "Our ranking of the ten best pizzerias this year.",
            "https://peps.python.org/pep-0703/\n"
            "PEP 703 - Making the Global Interpreter Lock Optional in CPython\n"
            "Proposal to build CPython without the GIL, with performance trade-offs.",
            "https://example.com/celebrity-news\n"
            "Celebrity gossip this week\n"
            "Who wore what at the premiere.",
            "https://example.com/football-scores\n"
            "Weekend football scores\n"
            "Full results and the league table.",
            "https://docs.python.org/3/howto/free-threading-python.html\n"
            "Python support for free threading\n"
            "How to use the free-threaded build and what it does to speed.",
        ],
        instructions=_TRIAGE_INSTRUCTIONS,
        relevant={0, 2, 5},
        limit=3,
    ),
    "nothing-matches": SelectionCase(
        query="how to configure a Kubernetes ingress controller",
        candidates=[
            "Title: Pancake recipe\nContent:\nWhisk flour, milk and eggs.",
            "Title: Beach holiday packing list\nContent:\nSunscreen, towel, hat.",
            "Title: Birthday party ideas\nContent:\nBalloons, cake and games.",
        ],
        instructions=RERANK_INSTRUCTIONS,
    ),
}


@pytest.fixture(scope="module")
def server_config() -> ServerConfig:
    config = create_config()
    if not (config.router.api_base and config.router.api_key):
        pytest.skip("ROUTER_API_BASE / ROUTER_API_KEY are not set in .env")
    return config


@pytest.fixture(params=MODEL_SOURCES, ids=[".".join(src) for src in MODEL_SOURCES])
async def chat_model(
    request: pytest.FixtureRequest, server_config: ServerConfig
) -> AsyncIterator:
    section, setting = request.param
    model_name = getattr(getattr(server_config, section), setting)
    if not model_name:
        pytest.skip(f"{section}.{setting} is not set in .env")
    async with httpx.AsyncClient(
        timeout=server_config.router.request_timeout_seconds
    ) as http_client:
        yield create_chat_model(model_name, server_config.router, http_client)


@pytest.mark.parametrize("case", CASES.values(), ids=CASES.keys())
async def test_first_reply_is_a_valid_selection_of_relevant_candidates(
    chat_model, case: SelectionCase
) -> None:
    selector = LlmSelector(
        chat_model,
        instructions=case.instructions,
        label="integration",
        attempts=1,
    )
    candidates = [Candidate(text=text) for text in case.candidates]

    positions = await selector.select(case.query, candidates, limit=case.limit)

    assert positions, "selection must never be empty for non-empty input"
    assert len(set(positions)) == len(positions)
    assert all(0 <= position < len(candidates) for position in positions)
    if case.limit is not None:
        assert len(positions) <= case.limit
    assert case.required <= set(positions), (
        f"required candidates {case.required} missing from {positions}"
    )
    assert len(positions) >= case.min_selected, (
        f"expected at least {case.min_selected} selected, got {len(positions)}"
    )
    if case.relevant:
        assert positions[0] in case.relevant, (
            f"most relevant first: got {positions}, expected one of {case.relevant}"
        )


async def test_reranker_keeps_relevant_vault_chunks_from_first_reply(
    chat_model,
) -> None:
    chunks = [
        Chunk(
            id=f"note{index}_0",
            content=content,
            title=title,
            description=None,
            source_path=f"note{index}.md",
            wikilink_name=f"note{index}",
            modified_at=1234.5,
            position=0,
            offset=0,
            file_size=len(content),
        )
        for index, (title, content) in enumerate(CHUNKING_NOTES)
    ]
    selector = LlmSelector(
        chat_model, instructions=RERANK_INSTRUCTIONS, label="integration", attempts=1
    )

    reranked = await SelectorReranker(selector).rerank(CHUNKING_QUERY, chunks)

    relevant_ids = {chunks[position].id for position in CHUNKING_RELEVANT}
    assert reranked, "reranking must never return an empty result"
    assert reranked[0].id in relevant_ids
