# Policy answer checker

Small, deterministic checker for comparing answer claims with a reference policy.

## Status

Stage 4: claim splitting, tokenization, evidence retrieval, numeric fact matching, negation checks, and per-claim verdicts are implemented. CLI output and answer-level summary are not implemented yet.

## Interface

The planned Python interface is `check(reference: str, answer: str) -> list[ClaimResult]`.
The four core verdict labels are `SUPPORTED`, `PARTIAL`, `UNSUPPORTED`, and `CONTRADICTED`.

## Run

Planned CLI: `python policy_checker.py --reference FILE --answer FILE`.
`--demo` resolves bundled fixtures from the `examples/` directory next to `policy_checker.py`, regardless of the current working directory. Demo checking is not implemented yet.

Exit codes: `0` means every claim is `SUPPORTED`, `1` means at least one claim is not `SUPPORTED`, and `2` means a usage error.

## Tests

Run the standard-library test suite with `python -m unittest`.

## Known limitations

The splitter uses sentence terminators followed by whitespace or end of text, plus newlines. It does not split on commas or semicolons, so compound claims joined with those marks remain one claim. It protects decimal points and the abbreviations `e.g.`, `i.e.`, `approx.`, and `etc.`. Filler removal recognizes a small set of exact phrases and will not catch every greeting or conversational aside. Fact extraction recognizes digits only; spelled-out numbers such as `thirty` are not extracted. Stemming is deliberately limited: `confirm` and `confirmation` remain different tokens because `-ation`, `-ion`, and `-ly` are not stemmed.

## One thing I'd change

To be filled in after reviewing the finished checker.

## How I used Codex

To be filled in with a short description of the assistance used.
