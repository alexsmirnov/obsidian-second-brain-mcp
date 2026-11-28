"""Shared selection of the records relevant to a query."""

from mcps.common.selection.aliases import make_aliases
from mcps.common.selection.interfaces import (
    Candidate,
    IRelevanceSelector,
    SelectionError,
)
from mcps.common.selection.llm_selector import LlmSelector

__all__ = [
    "Candidate",
    "IRelevanceSelector",
    "LlmSelector",
    "SelectionError",
    "make_aliases",
]
