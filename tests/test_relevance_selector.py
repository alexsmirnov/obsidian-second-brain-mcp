"""Contract tests for the shared relevance selection component."""

import asyncio
from typing import Any

import pytest
from langchain_core.messages import HumanMessage, SystemMessage

from mcps.common.selection import (
    Candidate,
    LlmSelector,
    SelectionError,
    make_aliases,
)
from tests.selection_fakes import UNUSABLE_REPLIES, Reply, ScriptedChatModel

ATTEMPTS = 2


def make_candidates(count: int) -> list[Candidate]:
    return [Candidate(text=f"record body {index}") for index in range(count)]


def make_selector(replies: list[Reply]) -> tuple[LlmSelector, ScriptedChatModel]:
    model = ScriptedChatModel(replies)
    selector = LlmSelector(
        model.as_chat_model(),
        instructions="Prefer official sources.",
        label="test",
        attempts=ATTEMPTS,
    )
    return selector, model


def test_make_aliases_returns_distinct_ids_without_digits() -> None:
    count = 5000  # past the width where aliases need a third syllable
    aliases = make_aliases(count)

    assert len(set(aliases)) == count
    assert not any(char.isdigit() for alias in aliases for char in alias)


def test_make_aliases_is_deterministic() -> None:
    assert make_aliases(10) == make_aliases(10)


def test_make_aliases_zero_returns_empty_list() -> None:
    assert make_aliases(0) == []


async def test_select_returns_positions_in_model_order() -> None:
    first, _, third = make_aliases(3)
    selector, _ = make_selector([{"ids": [third, first]}])

    result = await selector.select("query", make_candidates(3))

    assert result == [2, 0]


async def test_select_accepts_bare_list_of_ids() -> None:
    first, _, third = make_aliases(3)
    selector, _ = make_selector([[third, first]])

    result = await selector.select("query", make_candidates(3))

    assert result == [2, 0]


async def test_select_ignores_duplicate_ids() -> None:
    first, second, _ = make_aliases(3)
    selector, _ = make_selector([{"ids": [first, first, second]}])

    result = await selector.select("query", make_candidates(3))

    assert result == [0, 1]


async def test_select_truncates_to_limit() -> None:
    first, second, third = make_aliases(3)
    selector, _ = make_selector([{"ids": [second, third, first]}])

    result = await selector.select("query", make_candidates(3), limit=2)

    assert result == [1, 2]


async def test_select_without_candidates_returns_empty_without_model_calls() -> None:
    selector, model = make_selector([])

    result = await selector.select("query", [])

    assert result == []
    assert model.calls == []


async def test_select_sends_instructions_and_candidates_to_model() -> None:
    first, second = make_aliases(2)
    selector, model = make_selector([{"ids": [first]}])

    await selector.select("what is rust", make_candidates(2), limit=1)

    system, human = model.calls[0]
    assert isinstance(system, SystemMessage)
    assert isinstance(human, HumanMessage)
    assert "Prefer official sources." in system.content
    assert "what is rust" in human.content
    assert all(
        text in human.content
        for text in (first, second, "record body 0", "record body 1")
    )


async def test_select_tells_model_the_json_reply_format_without_real_ids() -> None:
    aliases = make_aliases(2)
    selector, model = make_selector([{"ids": [aliases[0]]}])

    await selector.select("query", make_candidates(2))

    system = model.calls[0][0]
    assert '{"ids": [' in system.content
    assert not any(alias in system.content for alias in aliases)


@pytest.mark.parametrize("unusable", UNUSABLE_REPLIES, ids=repr)
async def test_select_reprompts_after_unusable_reply_then_succeeds(
    unusable: dict[str, Any],
) -> None:
    first, _ = make_aliases(2)
    selector, model = make_selector([unusable, {"ids": [first]}])

    result = await selector.select("query", make_candidates(2))

    assert result == [0]
    assert len(model.calls) == 2


@pytest.mark.parametrize("unusable", UNUSABLE_REPLIES, ids=repr)
async def test_select_raises_selection_error_when_every_attempt_is_unusable(
    unusable: dict[str, Any],
) -> None:
    selector, model = make_selector([unusable] * ATTEMPTS)

    with pytest.raises(SelectionError):
        await selector.select("query", make_candidates(2))

    assert len(model.calls) == ATTEMPTS


@pytest.mark.parametrize("limit", [0, -1])
async def test_select_rejects_limit_below_one(limit: int) -> None:
    selector, model = make_selector([])

    with pytest.raises(ValueError, match="limit"):
        await selector.select("query", make_candidates(2), limit=limit)

    assert model.calls == []


async def test_select_does_not_swallow_cancellation() -> None:
    selector, _ = make_selector([asyncio.CancelledError()])

    with pytest.raises(asyncio.CancelledError):
        await selector.select("query", make_candidates(2))


async def test_select_error_message_says_why_the_reply_was_rejected() -> None:
    selector, _ = make_selector([{"ids": []}] * ATTEMPTS)

    with pytest.raises(SelectionError, match="validation error"):
        await selector.select("query", make_candidates(2))


async def test_select_wraps_model_failure_in_selection_error() -> None:
    selector, _ = make_selector([RuntimeError("boom")])

    with pytest.raises(SelectionError) as raised:
        await selector.select("query", make_candidates(2))

    assert isinstance(raised.value.__cause__, RuntimeError)
