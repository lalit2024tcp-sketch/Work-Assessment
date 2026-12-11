"""Deterministic policy answer checker with claim splitting, retrieval, and verdicts."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from pathlib import Path

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"

# Chosen once from score_table.py output, not adjusted afterwards to make tests pass.
UNSUPPORTED_RELEVANCE_THRESHOLD = 0.30
# The supported paraphrase scores about 0.74, only 0.04 above 0.70; the in-between claim scores about 0.64.
SUPPORTED_RELEVANCE_THRESHOLD = 0.70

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


@dataclass(frozen=True)
class Fact:
    value: Decimal
    family: str
    display: str


@dataclass(frozen=True)
class FactMatch:
    conflicts: tuple[tuple[Fact, Fact], ...]
    extras: tuple[Fact, ...]


_NUMBER_FACT = re.compile(
    r"(?<![\w.])(?P<currency>\$)?(?P<number>\d[\d,]*(?:\.\d+)?)"
    r"(?:\s*(?:-\s*)?(?P<unit>business\s+days?|hours?|hrs?|days?|weeks?|months?|years?|dollars?|percent|%)(?![A-Za-z]))?",
    re.IGNORECASE,
)
_NON_ASSERTION = re.compile(r"\b(?:not\s+(?:specified|stated|mentioned)|unspecified)\b", re.IGNORECASE)
_NEGATION = re.compile(r"\b(?:not|no|never|cannot)\b|n['’]t\b", re.IGNORECASE)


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


def extract_facts(text: str) -> list[Fact]:
    """Extract digit-based numeric facts and normalize supported units."""
    facts: list[Fact] = []
    for match in _NUMBER_FACT.finditer(text):
        number = Decimal(match.group("number").replace(",", ""))
        raw_unit = (match.group("unit") or "").casefold().strip()
        display = match.group(0).strip()

        if match.group("currency") or raw_unit.startswith("dollar"):
            family, value = "money", number
        elif raw_unit in {"%", "percent"}:
            family, value = "percentage", number
        elif raw_unit.startswith("business"):
            family, value = "business_days", number
        elif raw_unit in {"hour", "hours", "hr", "hrs"}:
            family, value = "time", number
        elif raw_unit.startswith("day"):
            family, value = "time", number * 24
        elif raw_unit.startswith("week"):
            family, value = "time", number * 168
        elif raw_unit.startswith("month"):
            family, value = "month", number
        elif raw_unit.startswith("year"):
            family, value = "year", number
        else:
            family, value = "number", number
        facts.append(Fact(value=value, family=family, display=display))
    return facts


def _same_fact(left: Fact, right: Fact) -> bool:
    return left.family == right.family and left.value == right.value


def match_facts(claim_facts: list[Fact], evidence_facts: list[Fact]) -> FactMatch:
    """Pair exact facts first, then find same-family conflicts and claim extras."""
    remaining_claims = set(range(len(claim_facts)))
    remaining_evidence = set(range(len(evidence_facts)))

    # Consume exact normalized matches first, regardless of list order.
    for claim_index, claim_fact in enumerate(claim_facts):
        for evidence_index, evidence_fact in enumerate(evidence_facts):
            if evidence_index in remaining_evidence and _same_fact(claim_fact, evidence_fact):
                remaining_claims.discard(claim_index)
                remaining_evidence.remove(evidence_index)
                break

    conflicts: list[tuple[Fact, Fact]] = []
    extras: list[Fact] = []
    # A leftover same-family evidence fact conflicts; no family counterpart means extra detail.
    for claim_index in sorted(remaining_claims):
        claim_fact = claim_facts[claim_index]
        evidence_index = next(
            (index for index in sorted(remaining_evidence) if evidence_facts[index].family == claim_fact.family),
            None,
        )
        if evidence_index is None:
            extras.append(claim_fact)
        else:
            conflicts.append((claim_fact, evidence_facts[evidence_index]))
            remaining_evidence.remove(evidence_index)
    return FactMatch(tuple(conflicts), tuple(extras))


def _is_non_assertion(text: str) -> bool:
    return bool(_NON_ASSERTION.search(text))


def _negation_polarity(text: str) -> bool | None:
    """Return polarity, or None when the sentence explicitly makes no assertion."""
    if _is_non_assertion(text):
        return None
    return bool(_NEGATION.search(text))


def _non_assertion_matches_claim(claim: str, evidence: list[tuple[str, float]]) -> bool:
    """Link a non-assertion to the claim when at least two content tokens overlap."""
    claim_terms = set(tokenize(claim))
    return any(
        _is_non_assertion(sentence) and len(claim_terms & set(tokenize(sentence))) >= 2
        for sentence, _ in evidence
    )


def check(reference: str, answer: str) -> list[ClaimResult]:
    """Return a verdict, evidence, score, and reason for each answer claim."""
    claims = split_claims(answer)
    reference_sentences = split_claims(reference)
    results: list[ClaimResult] = []

    for claim in claims:
        retrieved = retrieve(claim, reference_sentences, top_k=2)
        top_score = retrieved[0][1] if retrieved else 0.0
        eligible_evidence = [(sentence, score) for sentence, score in retrieved if score >= UNSUPPORTED_RELEVANCE_THRESHOLD]
        evidence = tuple(sentence for sentence, _ in eligible_evidence)
        if not evidence and retrieved:
            evidence = (retrieved[0][0],)

        # Low relevance has no usable evidence to support the claim.
        if top_score < UNSUPPORTED_RELEVANCE_THRESHOLD:
            verdict, reason = Verdict.UNSUPPORTED, f"best evidence relevance {top_score:.2f} is below {UNSUPPORTED_RELEVANCE_THRESHOLD:.2f}"
        # Negation conflict requires a strong top match and an asserting evidence sentence.
        elif retrieved and top_score >= 0.50 and not _is_non_assertion(retrieved[0][0]):
            claim_polarity = _negation_polarity(claim)
            evidence_polarity = _negation_polarity(retrieved[0][0])
            if claim_polarity is not None and evidence_polarity is not None and claim_polarity != evidence_polarity:
                verdict = Verdict.CONTRADICTED
                reason = f'reference has opposite negation polarity: "{retrieved[0][0]}"'
            else:
                verdict = None
                reason = ""
        else:
            verdict = None
            reason = ""

        if verdict is None:
            claim_facts = extract_facts(claim)
            evidence_facts = [fact for sentence, _ in eligible_evidence for fact in extract_facts(sentence)]
            fact_match = match_facts(claim_facts, evidence_facts)
            not_specified = bool(claim_facts) and _non_assertion_matches_claim(claim, eligible_evidence)

            # Conflicting values contradict unless a matching predicate is explicitly unspecified.
            if fact_match.conflicts and not not_specified:
                claim_fact, evidence_fact = fact_match.conflicts[0]
                verdict = Verdict.CONTRADICTED
                reason = f"claim says {claim_fact.display}, reference says {evidence_fact.display}"
            # Extra facts or a relevant non-assertion are only partially supported.
            elif not_specified:
                verdict, reason = Verdict.PARTIAL, "the reference says this is not specified"
            elif fact_match.extras:
                extra = fact_match.extras[0]
                verdict, reason = Verdict.PARTIAL, f"extra detail not found in the reference: {extra.display}"
            # High relevance with no conflicts or extras supports the claim.
            elif top_score >= SUPPORTED_RELEVANCE_THRESHOLD:
                verdict = Verdict.SUPPORTED
                reason = f'claim is covered by the matching evidence sentence: "{retrieved[0][0]}"'
            # Medium relevance is partial; report claim tokens with no evidence coverage.
            else:
                evidence_terms = {token for sentence, _ in eligible_evidence for token in tokenize(sentence)}
                uncovered = [token for token in tokenize(claim) if token not in evidence_terms]
                verdict = Verdict.PARTIAL
                if not uncovered:
                    reason = "claim words are spread across several reference sentences; none covers the whole claim"
                else:
                    reason = "only part of the claim is covered by the reference; uncovered claim words: " + ", ".join(uncovered)

        results.append(ClaimResult(claim, verdict, evidence, top_score, reason))
    return results


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Check answer claims against a policy reference.")
    parser.add_argument("--reference", type=Path, help="Path to the reference text file")
    parser.add_argument("--answer", type=Path, help="Path to the answer text file")
    parser.add_argument("--json", action="store_true", help="Print results as JSON")
    parser.add_argument("--demo", action="store_true", help="Run all bundled example cases")
    return parser


def _summary_counts(results: list[ClaimResult]) -> dict[str, int]:
    return {verdict.value: sum(result.verdict == verdict for result in results) for verdict in Verdict}


def _emit_ascii(text: str, stream: object = None) -> None:
    output = stream if stream is not None else sys.stdout
    safe_text = text.encode("ascii", "backslashreplace").decode("ascii")
    print(safe_text, file=output)


def _print_text_results(results: list[ClaimResult]) -> None:
    if not results:
        _emit_ascii("No claims found in the answer.")
    for index, result in enumerate(results, start=1):
        if index > 1:
            print()
        _emit_ascii(f"Claim {index}")
        _emit_ascii(f"Verdict: {result.verdict.value}")
        _emit_ascii(f"Relevance score: {result.relevance_score:.2f}")
        _emit_ascii(f"Claim text: {result.claim}")
        label = "Closest reference sentence (not supporting):" if result.verdict == Verdict.UNSUPPORTED else "Evidence:"
        _emit_ascii(label)
        if result.evidence:
            for sentence in result.evidence:
                _emit_ascii(f"- {sentence}")
        else:
            _emit_ascii("- (none)")
        _emit_ascii(f"Reason: {result.reason}")
    counts = _summary_counts(results)
    _emit_ascii(
        f"Summary: {len(results)} {'claim' if len(results) == 1 else 'claims'}: "
        + ", ".join(f"{counts[verdict.value]} {verdict.value}" for verdict in Verdict)
    )


def _print_json_results(results: list[ClaimResult]) -> None:
    payload = {
        "results": [
            {
                "claim": result.claim,
                "verdict": result.verdict.value,
                "evidence": list(result.evidence),
                "relevance_score": round(result.relevance_score, 3),
                "reason": result.reason,
            }
            for result in results
        ],
        "summary": {"total": len(results), **_summary_counts(results)},
    }
    # ensure_ascii keeps JSON output safe for legacy Windows console encodings.
    _emit_ascii(json.dumps(payload, ensure_ascii=True, indent=2))


def _read_utf8(path: Path, label: str) -> str | None:
    try:
        return path.read_text(encoding="utf-8-sig")
    except (OSError, UnicodeError) as error:
        safe_path = str(path).replace("\r", " ").replace("\n", " ")
        _emit_ascii(f"Error: cannot read {label} file '{safe_path}' ({type(error).__name__})", sys.stderr)
        return None


def _run_demo() -> int:
    expected_path = EXAMPLES_DIR / "expected.json"
    expected_text = _read_utf8(expected_path, "expected verdicts")
    if expected_text is None:
        return 2
    try:
        expected_by_key = json.loads(expected_text)
    except json.JSONDecodeError:
        _emit_ascii(f"Error: invalid JSON in '{expected_path}'", sys.stderr)
        return 2

    reference = _read_utf8(EXAMPLES_DIR / "reference.txt", "reference")
    if reference is None:
        return 2

    all_match = True
    for key, expected_verdicts in expected_by_key.items():
        answer_path = EXAMPLES_DIR / f"answer_{key}.txt"
        answer = _read_utf8(answer_path, f"answer for {key}")
        if answer is None:
            return 2
        results = check(reference, answer)
        actual_verdicts = [result.verdict.value for result in results]
        matched = actual_verdicts == expected_verdicts
        all_match = all_match and matched

        _emit_ascii(f"Demo case: {key}")
        _emit_ascii("Expected verdicts: " + (", ".join(expected_verdicts) or "(none)"))
        _emit_ascii("Actual verdicts: " + (", ".join(actual_verdicts) or "(none)"))
        _emit_ascii("MATCH" if matched else "MISMATCH")
        print()
        _print_text_results(results)
        print()
    return 0 if all_match else 1


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.demo:
        if args.reference is not None or args.answer is not None or args.json:
            parser.error("--demo cannot be combined with --reference, --answer, or --json")
        return _run_demo()
    if args.reference is None or args.answer is None:
        parser.error("--reference and --answer are required unless --demo is used")
    reference = _read_utf8(args.reference, "reference")
    if reference is None:
        return 2
    if not split_claims(reference):
        _emit_ascii("Error: reference contains no sentences", sys.stderr)
        return 2
    answer = _read_utf8(args.answer, "answer")
    if answer is None:
        return 2

    results = check(reference, answer)
    if args.json:
        _print_json_results(results)
        if not results:
            _emit_ascii("No claims found in the answer.", sys.stderr)
    else:
        _print_text_results(results)
    return 0 if results and all(result.verdict == Verdict.SUPPORTED for result in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
