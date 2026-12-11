# Policy answer checker

Small, deterministic checker for comparing answer claims with a reference policy.

## Status

Stage 5: claim splitting, retrieval, per-claim verdicts, text/JSON CLI output, and demo checks are implemented.

## Interface

The Python interface is `check(reference: str, answer: str) -> list[ClaimResult]`.
The four core verdict labels are `SUPPORTED`, `PARTIAL`, `UNSUPPORTED`, and `CONTRADICTED`.

## Run

```text
python policy_checker.py --demo
python policy_checker.py --reference examples/reference.txt --answer examples/answer_supported.txt
python policy_checker.py --reference examples/reference.txt --answer examples/answer_supported.txt --json
python -m unittest
```

`--demo` finds fixtures relative to `policy_checker.py` and returns `0` when every actual verdict list matches `examples/expected.json`, or `1` if any case mismatches. In a regular check, exit code `0` means at least one claim exists and every claim is `SUPPORTED`; `1` means a claim is not supported or no claims were found; `2` means a usage or file-reading error. Text output includes per-claim evidence and reasons plus a verdict-count summary. `--json` prints one JSON object with results and summary counts.

## Tests

Run the standard-library test suite with `python -m unittest`.
Tested with Python 3.13.5.

## Known limitations

The splitter uses sentence terminators followed by whitespace or end of text, plus newlines. It does not split on commas or semicolons, so compound claims joined with those marks remain one claim. It protects decimal points and the abbreviations `e.g.`, `i.e.`, `approx.`, and `etc.`. Filler removal recognizes a small set of exact phrases and will not catch every greeting or conversational aside. Fact extraction recognizes digits only; spelled-out numbers such as `thirty` are not extracted. Evidence output lists sentences above the relevance threshold, or the closest sentence when none qualify. Negation compares the claim only with the top evidence sentence, so a claim that blends details supported by different sentences can miss a contradiction. Stemming is deliberately limited: `confirm` and `confirmation` remain different tokens because `-ation`, `-ion`, and `-ly` are not stemmed.

## One thing I'd change

To be filled in after reviewing the finished checker.

## How I used Codex

To be filled in with a short description of the assistance used.
