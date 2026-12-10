"""Deterministic policy-answer checker (implementation scaffold)."""

from __future__ import annotations

import argparse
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
