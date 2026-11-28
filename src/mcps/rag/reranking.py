"""Provider-neutral reranking for RAG search results."""

import logging
from abc import ABC, abstractmethod

from mcps.common.selection import Candidate, IRelevanceSelector

from .interfaces import Chunk

logger = logging.getLogger("mcps.rag.reranking")

RERANK_INSTRUCTIONS = """
You rerank search results from a personal notes vault.
The reader prefers extra context over missing something important,
so favor recall over precision.
Select every chunk that helps answer the query.
Also select every chunk about a related topic: background, an example, a tool,
a method, a comparison, or a reference that the query names or implies.
When you are unsure whether a chunk is related, select it.
Leave out only the chunks that are clearly about something else.
Put the chunks that answer the query directly first.
""".strip()


class IRerankingService(ABC):
    """Interface for asynchronous search-result reranking."""

    @abstractmethod
    async def rerank(self, query: str, chunks: list[Chunk]) -> list[Chunk]:
        """Return the relevant chunks, most relevant first.

        Raises:
            SelectionError: the relevant chunks could not be determined.
        """


class SelectorReranker(IRerankingService):
    """Rerank chunks by asking a relevance selector which ones matter."""

    def __init__(self, selector: IRelevanceSelector) -> None:
        self._selector = selector

    async def rerank(self, query: str, chunks: list[Chunk]) -> list[Chunk]:
        if not chunks:
            return []

        positions = await self._selector.select(
            query, [_to_candidate(chunk) for chunk in chunks]
        )
        selected = [chunks[position] for position in positions]
        logger.info("Rerank kept %s chunks from %s", len(selected), len(chunks))
        return selected


def _to_candidate(chunk: Chunk) -> Candidate:
    lines = [f"Title: {chunk.title or chunk.wikilink_name}"]
    if chunk.description:
        lines.append(f"Description: {chunk.description}")
    lines.append(f"Content:\n{chunk.content}")
    return Candidate(text="\n".join(lines))
