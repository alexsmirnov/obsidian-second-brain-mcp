"""Contract for choosing the records that are relevant to a query."""

from abc import ABC, abstractmethod
from collections.abc import Sequence

from pydantic import BaseModel

__all__ = ["Candidate", "IRelevanceSelector", "SelectionError"]


class SelectionError(Exception):
    """A selector could not produce a usable selection."""


class Candidate(BaseModel):
    """One record offered to a selector, already rendered as text by the caller."""

    text: str


class IRelevanceSelector(ABC):
    """Picks the candidates that are relevant to a query.

    For non-empty input an implementation returns at least one position or raises
    :class:`SelectionError`; it never returns an empty selection silently. Callers
    own the fallback policy.
    """

    @abstractmethod
    async def select(
        self,
        query: str,
        candidates: Sequence[Candidate],
        limit: int | None = None,
    ) -> list[int]:
        """Return positions in ``candidates``, most relevant first, at most ``limit``.

        Raises:
            SelectionError: no usable selection could be produced.
            ValueError: ``limit`` is below 1. This is a caller bug, not a selection
                failure.
        """
