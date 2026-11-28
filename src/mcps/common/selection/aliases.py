"""Short textual IDs that models cannot confuse with counts or positions."""

__all__ = ["make_aliases"]

_SYLLABLES = tuple(
    consonant + vowel for consonant in "bdfgklmnprstvz" for vowel in "aeiou"
)
_MIN_SYLLABLES = 2


def make_aliases(count: int) -> list[str]:
    """Return ``count`` distinct, deterministic, digit-free IDs such as ``kabo``."""
    length = _MIN_SYLLABLES
    while len(_SYLLABLES) ** length < count:
        length += 1
    return [_alias(index, length) for index in range(count)]


def _alias(index: int, length: int) -> str:
    syllables: list[str] = []
    for _ in range(length):
        index, digit = divmod(index, len(_SYLLABLES))
        syllables.append(_SYLLABLES[digit])
    return "".join(reversed(syllables))
