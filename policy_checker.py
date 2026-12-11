"""Deterministic policy-answer checker; splitting and retrieval are implemented."""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"

# Threshold values are intentionally unset until the retrieval scores are reviewed.
UNSUPPORTED_RELEVANCE_THRESHOLD: float | None = None
SUPPORTED_RELEVANCE_THRESHOLD: float | None = None

_STOPWORDS = {
    "the", "a", "an", "is", "are", "be", "to", "of", "in", "on",
    "from", "by", "and", "or", "it", "this", "that", "can", "may", "will",
}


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


_ABBREVIATIONS = ("e.g.", "i.e.", "approx.")
_FILLER = {
    "sure",
    "thanks for asking",
    "let me know if you need anything else",
    "hope this helps",
    "happy to help",
    "of course",
    "certainly",
}
_BULLET_PREFIX = re.compile(r"^\s*(?:[-*•]\s+|\d+[.)]\s+)")


def _is_sentence_boundary(line: str, index: int) -> bool:
    """Whether punctuation at index ends a sentence within a line."""
    char = line[index]
    # Requiring whitespace or end after punctuation also protects decimal points.
    if char not in ".!?" or (index + 1 < len(line) and not line[index + 1].isspace()):
        return False

    if char == ".":
        prefix = line[: index + 1].casefold()
        if any(prefix.endswith(abbreviation) for abbreviation in _ABBREVIATIONS):
            return False
        if prefix.endswith("etc."):
            next_word = re.match(r"\s*([A-Za-z])", line[index + 1 :])
            if next_word and next_word.group(1).islower():
                return False

    return True


def _is_filler(fragment: str) -> bool:
    normalized = re.sub(r"[\s.!?]+$", "", fragment).strip().casefold()
    return normalized in _FILLER


def split_claims(text: str) -> list[str]:
    """Split text into claims, joining hard-wrapped lines and dropping filler.

    Commas and semicolons are retained, so compound claims joined with them stay
    together for the checker to assess as one claim. A line break splits only
    after sentence punctuation, before a blank line, or before a bullet item.
    """
    claims: list[str] = []
    logical_lines: list[str] = []
    current = ""
    previous_ends_sentence = False

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        starts_bullet = bool(_BULLET_PREFIX.match(raw_line))
        if not stripped:
            if current:
                logical_lines.append(current)
                current = ""
            previous_ends_sentence = False
            continue

        if current and (previous_ends_sentence or starts_bullet):
            logical_lines.append(current)
            current = ""

        line = _BULLET_PREFIX.sub("", raw_line, count=1).strip()
        if line:
            current = f"{current} {line}".strip() if current else line
        previous_ends_sentence = stripped.endswith((".", "!", "?"))

    if current:
        logical_lines.append(current)

    for line in logical_lines:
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


def _collapse_doubled_consonant(token: str) -> str:
    """Collapse doubled consonants other than ss and ll."""
    doubled = len(token) > 1 and token[-1] == token[-2] and token[-1] not in "aeiou"
    return token[:-1] if doubled and token[-2:] not in {"ss", "ll"} else token


def _stem(token: str) -> str:
    """Apply a few readable suffix rules so common inflections share a stem."""
    # Strip -able while preserving the shared refund stem.
    if len(token) > 4 and token.endswith("able"):
        token = token[:-4]
    # Strip -ing and collapse doubled consonants except ss and ll.
    elif len(token) > 5 and token.endswith("ing"):
        token = _collapse_doubled_consonant(token[:-3])
    # Strip -ed and collapse doubled consonants except ss and ll.
    elif len(token) > 3 and token.endswith("ed"):
        token = _collapse_doubled_consonant(token[:-2])
    # Strip plural -s, except endings that are part of ss, us, or is.
    elif len(token) > 3 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        token = token[:-1]
    # Strip a final silent -e so issue and issued both become issu.
    if len(token) > 4 and token.endswith("e"):
        token = token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase, split on non-alphanumeric characters, remove stopwords, stem."""
    # Unicode alphanumeric runs keep words and numeric facts while splitting punctuation.
    raw_tokens = re.findall(r"[^\W_]+", text.casefold())
    # Remove only listed function words; negations, quantifiers, units, and facts stay.
    return [_stem(token) for token in raw_tokens if token not in _STOPWORDS]


def retrieve(
    claim: str,
    reference_sentences: list[str] | tuple[str, ...],
    top_k: int = 2,
) -> list[tuple[str, float]]:
    """Rank reference sentences by IDF-weighted coverage of claim tokens."""
    if top_k <= 0 or not reference_sentences:
        return []

    claim_tokens = set(tokenize(claim))
    sentence_tokens = [set(tokenize(sentence)) for sentence in reference_sentences]
    document_count = len(sentence_tokens)
    document_frequency: dict[str, int] = {}
    for tokens in sentence_tokens:
        for token in tokens:
            document_frequency[token] = document_frequency.get(token, 0) + 1

    # Smooth IDF and add 1 so every term has positive weight, even ubiquitous terms.
    idf = {
        token: math.log((document_count + 1) / (frequency + 1)) + 1
        for token, frequency in document_frequency.items()
    }
    # Use support-oriented coverage instead of cosine: evidence should cover claim
    # content, while cosine's document-length denominator penalizes longer evidence.
    # Claim words absent from the reference get the highest IDF weight, so invented words count most against support.
    weights = {token: math.log(document_count + 1) + 1 for token in claim_tokens}
    for token in claim_tokens:
        if token in idf:
            weights[token] = idf[token]
    total_weight = sum(weights.values())

    scored: list[tuple[str, float, int]] = []
    for sentence, tokens in zip(reference_sentences, sentence_tokens):
        covered_weight = sum(weights[token] for token in claim_tokens if token in tokens)
        score = covered_weight / total_weight if total_weight else 0.0
        scored.append((sentence, score, len(sentence)))

    # Python's stable sort preserves source order after score and shorter-length ties.
    scored.sort(key=lambda item: (-item[1], item[2]))
    return [(sentence, score) for sentence, score, _ in scored[:top_k]]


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
