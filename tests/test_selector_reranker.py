"""Contract tests for reranking vault chunks through a relevance selector."""

import pytest
from langchain_core.messages import HumanMessage

from mcps.common.selection import LlmSelector, SelectionError, make_aliases
from mcps.rag.interfaces import Chunk
from mcps.rag.reranking import RERANK_INSTRUCTIONS, SelectorReranker
from tests.selection_fakes import UNUSABLE_REPLIES, Reply, ScriptedChatModel

ATTEMPTS = 2


def make_chunk(
    id_: str,
    content: str,
    title: str | None = None,
    description: str | None = None,
) -> Chunk:
    return Chunk(
        id=id_,
        content=content,
        title=title,
        description=description,
        source_path=f"{id_}.md",
        wikilink_name=id_,
        modified_at=1234.345,
        position=0,
        offset=0,
        file_size=len(content),
    )


def make_reranker(replies: list[Reply]) -> tuple[SelectorReranker, ScriptedChatModel]:
    model = ScriptedChatModel(replies)
    selector = LlmSelector(
        model.as_chat_model(),
        instructions=RERANK_INSTRUCTIONS,
        label="rerank",
        attempts=ATTEMPTS,
    )
    return SelectorReranker(selector), model


async def test_rerank_without_chunks_returns_empty_without_model_calls() -> None:
    reranker, model = make_reranker([])

    result = await reranker.rerank("query", [])

    assert result == []
    assert model.calls == []


async def test_rerank_returns_selected_chunks_in_model_order() -> None:
    first, _, third = make_aliases(3)
    reranker, _ = make_reranker([{"ids": [third, first]}])
    chunks = [
        make_chunk("low", "related"),
        make_chunk("ignored", "not needed"),
        make_chunk("high", "directly answers"),
    ]

    result = await reranker.rerank("query", chunks)

    assert [chunk.id for chunk in result] == ["high", "low"]


async def test_rerank_shows_query_and_chunk_text_to_model() -> None:
    reranker, model = make_reranker([{"ids": [make_aliases(1)[0]]}])
    chunk = make_chunk(
        "doc", "body text", title="Doc title", description="what it covers"
    )

    await reranker.rerank("what is rust", [chunk])

    human = model.calls[0][1]
    assert isinstance(human, HumanMessage)
    assert all(
        text in human.content
        for text in ("what is rust", "Doc title", "what it covers", "body text")
    )


async def test_rerank_titles_chunk_by_note_name_when_title_is_missing() -> None:
    reranker, model = make_reranker([{"ids": [make_aliases(1)[0]]}])

    await reranker.rerank("query", [make_chunk("note-name", "body")])

    assert "note-name" in model.calls[0][1].content


@pytest.mark.parametrize("unusable", UNUSABLE_REPLIES, ids=repr)
async def test_rerank_raises_selection_error_instead_of_returning_empty(
    unusable: dict,
) -> None:
    reranker, _ = make_reranker([unusable] * ATTEMPTS)

    with pytest.raises(SelectionError):
        await reranker.rerank("query", [make_chunk("doc", "content")])
