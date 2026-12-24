"""Trim inference profiles. A smaller native search is independent of the scoring path."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Profile:
    budget: str
    ensemble: bool
    weft_min_rotors: int | None
    archive_only: bool = False


PROFILES = {
    "sprint": Profile("thirtysecond", False, None, archive_only=True),
    "scout": Profile("sixteenth", False, None),
    "cruise": Profile("quarter", True, None),
    "deep": Profile("full", True, 4),
}
DEFAULT = "deep"
