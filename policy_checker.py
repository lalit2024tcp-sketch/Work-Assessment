"""Deterministic policy-answer checker (implementation scaffold)."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"


class Verdict(str, Enum):
    SUPPORTED = "SUPPORTED"
    PARTIAL = "PARTIAL"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTED = "CONTRADICTED"


@dataclass(frozen=True)
class ClaimResult:
    claim: str
    verdict: Verdict
    evidence: tuple[str, ...]
    relevance_score: float
    reason: str


_ABBREVIATIONS = ("e.g.", "i.e.", "approx.", "etc.")
_FILLER = {
    "sure",
    "thanks for asking",
    "let me know if you need anything else",
}
_BULLET_PREFIX = re.compile(r"^\s*(?:[-*]\s+|\d+\.\s+)")


def _is_sentence_boundary(line: str, index: int) -> bool:
    """Whether punctuation at index ends a sentence within a line."""
    char = line[index]
    if char not in ".!?" or (index + 1 < len(line) and not line[index + 1].isspace()):
        return False

    if char == ".":
        before = line[index - 1] if index else ""
        after = line[index + 1] if index + 1 < len(line) else ""
        if before.isdigit() and after.isdigit():
            return False
        prefix = line[: index + 1].casefold()
        if any(prefix.endswith(abbreviation) for abbreviation in _ABBREVIATIONS):
            return False

    return True


def _is_filler(fragment: str) -> bool:
    normalized = re.sub(r"[\s.!?]+$", "", fragment).strip().casefold()
    return normalized in _FILLER


def split_claims(text: str) -> list[str]:
    """Split text on sentence endings and newlines, dropping empty/filler parts.

    Commas and semicolons are retained, so compound claims joined with them stay
    together for the checker to assess as one claim.
    """
    claims: list[str] = []
    for raw_line in text.splitlines():
        line = _BULLET_PREFIX.sub("", raw_line, count=1).strip()
        if not line:
            continue

        start = 0
        for index in range(len(line)):
            if _is_sentence_boundary(line, index):
                fragment = line[start : index + 1].strip()
                if fragment and not _is_filler(fragment):
                    claims.append(fragment)
                start = index + 1

        fragment = line[start:].strip()
        if fragment and not _is_filler(fragment):
            claims.append(fragment)
    return claims


def check(reference: str, answer: str) -> list[ClaimResult]:
    """Return a verdict and evidence for each atomic claim in *answer*."""
    raise NotImplementedError("claim checking will be implemented in the next stage")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check answer claims against a policy reference.")
    parser.add_argument("--reference", type=Path, help="Path to the reference text file")
    parser.add_argument("--answer", type=Path, help="Path to the answer text file")
    parser.add_argument("--json", action="store_true", help="Print results as JSON")
    parser.add_argument("--demo", action="store_true", help="Run all bundled example cases")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.demo:
        # Resolve bundled fixtures from this module's location, independent of cwd.
        if not EXAMPLES_DIR.is_dir():
            parser.error(f"demo examples directory not found: {EXAMPLES_DIR}")
        parser.error(f"demo checking is not implemented yet (fixtures: {EXAMPLES_DIR})")
    if args.reference is None or args.answer is None:
        parser.error("--reference and --answer are required unless --demo is used")
    parser.error("checking and demo execution will be added in later stages")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
