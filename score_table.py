"""Print top-two evidence retrieval scores for fixtures and extra probe claims."""

from policy_checker import EXAMPLES_DIR, retrieve, split_claims


EXTRA_PROBE_CLAIMS = [
    "Refunds can be requested by calling the 24-hour hotline.",
    "Gift cards can be refunded.",
    "You will receive an email confirming your request.",
    "Support is available on weekends.",
    "Premium members receive free express delivery on every order.",
]


def main() -> None:
    reference = (EXAMPLES_DIR / "reference.txt").read_text(encoding="utf-8")
    reference_sentences = split_claims(reference)
    print("| Source | Claim | Rank | Score | Evidence sentence |")
    print("|---|---|---:|---:|---|")

    claims: list[tuple[str, str]] = []
    for answer_path in sorted(EXAMPLES_DIR.glob("answer_*.txt")):
        answer_text = answer_path.read_text(encoding="utf-8")
        claims.extend((answer_path.stem.removeprefix("answer_"), claim) for claim in split_claims(answer_text))
    claims.extend(("probe", claim) for claim in EXTRA_PROBE_CLAIMS)

    for source, claim in claims:
        for rank, (sentence, score) in enumerate(retrieve(claim, reference_sentences, top_k=2), start=1):
            print(f"| {source} | {claim} | {rank} | {score:.4f} | {sentence} |")


if __name__ == "__main__":
    main()
