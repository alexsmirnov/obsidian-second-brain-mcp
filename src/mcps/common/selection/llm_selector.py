"""Relevance selection with one structured-output chat model call."""

import logging
from collections.abc import Sequence
from typing import Any, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import (
    BaseModel,
    Field,
    create_model,
    field_validator,
    model_validator,
)

from mcps.common.ai_models import DEFAULT_PARSE_ATTEMPTS, invoke_structured
from mcps.common.selection.aliases import make_aliases
from mcps.common.selection.interfaces import (
    Candidate,
    IRelevanceSelector,
    SelectionError,
)

__all__ = ["LlmSelector"]

logger = logging.getLogger(__name__)

_SYSTEM_PROMPT = """
You select the candidates that are relevant to a query.

Reply with one JSON object and nothing else, in this shape:
{{"ids": ["<id of the most relevant candidate>", "<id of the next one>"]}}
Use exactly the key "ids". Do not reply with plain text.

Rules:
- Copy each ID exactly from the id attribute of a candidate.
- Order the IDs from the most relevant to the least relevant.
- Always select at least one candidate.
  If nothing matches well, select the closest one.
- Never select more candidates than the limit, when a limit is given.

Task guidance:
{instructions}
""".strip()

_IDS_DESCRIPTION = "IDs of the relevant candidates, most relevant first."


class _Selection(BaseModel):
    """Base of the per-call reply schema; subclasses narrow ``ids`` to offered IDs."""

    ids: list[str]

    @model_validator(mode="before")
    @classmethod
    def _wrap_bare_list(cls, data: Any) -> Any:
        """Accept a bare JSON array of IDs, which some models return."""
        return {"ids": data} if isinstance(data, list) else data

    @field_validator("ids")
    @classmethod
    def _require_at_least_one(cls, ids: list[str]) -> list[str]:
        if not ids:
            raise ValueError("Select at least one candidate ID.")
        return ids


def _selection_schema(aliases: Sequence[str]) -> type[_Selection]:
    """Reply schema whose ``ids`` accept only the offered aliases."""
    offered_ids = list[Literal[*aliases]]  # pyright: ignore[reportInvalidTypeForm]
    return create_model(
        "Selection",
        __base__=_Selection,
        ids=(offered_ids, Field(description=_IDS_DESCRIPTION)),
    )


def _render_request(
    query: str,
    aliases: Sequence[str],
    candidates: Sequence[Candidate],
    limit: int | None,
) -> str:
    records = "\n".join(
        f'<candidate id="{alias}">\n{candidate.text}\n</candidate>'
        for alias, candidate in zip(aliases, candidates, strict=True)
    )
    limit_line = f"Limit: {limit}\n" if limit is not None else ""
    return f"Query:\n{query}\n\n{limit_line}Candidates:\n{records}"


class LlmSelector(IRelevanceSelector):
    """Asks a chat model to pick candidates by short textual IDs.

    Candidates are shown under generated IDs instead of positions, because models
    miscount positions. An empty or unknown reply fails validation and is
    re-prompted by :func:`invoke_structured`; when attempts run out,
    :class:`SelectionError` is raised.
    """

    def __init__(
        self,
        model: BaseChatModel,
        *,
        instructions: str,
        label: str,
        attempts: int = DEFAULT_PARSE_ATTEMPTS,
    ) -> None:
        self._model = model
        self._system_prompt = _SYSTEM_PROMPT.format(instructions=instructions)
        self._label = label
        self._attempts = attempts

    async def select(
        self,
        query: str,
        candidates: Sequence[Candidate],
        limit: int | None = None,
    ) -> list[int]:
        if limit is not None and limit < 1:
            raise ValueError("limit must be at least 1")
        if not candidates:
            return []

        aliases = make_aliases(len(candidates))
        messages = [
            SystemMessage(content=self._system_prompt),
            HumanMessage(content=_render_request(query, aliases, candidates, limit)),
        ]
        try:
            reply = await invoke_structured(
                self._model,
                _selection_schema(aliases),
                messages,
                attempts=self._attempts,
                label=self._label,
                strict=True,
            )
        except Exception as error:
            # StructuredOutputError carries only the label; its cause says why.
            reason = error.__cause__ or error
            raise SelectionError(f"{self._label} selection failed: {reason}") from error

        positions = {alias: position for position, alias in enumerate(aliases)}
        selected = [positions[alias] for alias in dict.fromkeys(reply.ids)][:limit]
        logger.info(
            "%s selected %d of %d candidates",
            self._label,
            len(selected),
            len(candidates),
        )
        return selected
