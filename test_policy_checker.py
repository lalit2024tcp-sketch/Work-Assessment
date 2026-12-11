"""Interface and behavior tests for splitting, retrieval, facts, negation, and verdicts."""

import unittest
from dataclasses import FrozenInstanceError
import json
import shutil
import subprocess
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from policy_checker import (
    EXAMPLES_DIR,
    ClaimResult,
    Verdict,
    _negation_polarity,
    _same_fact,
    check,
    extract_facts,
    match_facts,
    main,
    retrieve,
    split_claims,
    tokenize,
)


class InterfaceTests(unittest.TestCase):
    def test_core_verdict_labels_are_available(self) -> None:
        self.assertEqual(
            {item.value for item in Verdict},
            {"SUPPORTED", "PARTIAL", "UNSUPPORTED", "CONTRADICTED"},
        )

    def test_result_is_frozen(self) -> None:
        result = ClaimResult(
            claim="Refunds go to the original payment method.",
            verdict=Verdict.SUPPORTED,
            evidence=("Refunds are issued to the original payment method.",),
            relevance_score=0.9,
            reason="The evidence states the same payment method.",
        )
        with self.assertRaises(FrozenInstanceError):
            result.claim = "Changed claim"  # type: ignore[misc]


class SplitClaimTests(unittest.TestCase):
    def test_each_example_answer_splits_to_expected_claim_count(self) -> None:
        expected = json.loads((EXAMPLES_DIR / "expected.json").read_text(encoding="utf-8"))
        for key in expected:
            with self.subTest(example=key):
                text = (EXAMPLES_DIR / f"answer_{key}.txt").read_text(encoding="utf-8")
                self.assertEqual(len(split_claims(text)), 2 if key == "supported" else 1)

    def test_reference_splits_into_nine_sentences(self) -> None:
        reference = (EXAMPLES_DIR / "reference.txt").read_text(encoding="utf-8")
        self.assertEqual(len(split_claims(reference)), 9)

    def test_expected_verdict_keys_have_answer_fixtures(self) -> None:
        expected = json.loads((EXAMPLES_DIR / "expected.json").read_text(encoding="utf-8"))
        for key in expected:
            with self.subTest(example=key):
                self.assertTrue((EXAMPLES_DIR / f"answer_{key}.txt").is_file())

    def test_does_not_split_decimal_or_thousands_separator(self) -> None:
        self.assertEqual(split_claims("A fee is 2.5%. Total is 1,000 dollars."), [
            "A fee is 2.5%.",
            "Total is 1,000 dollars.",
        ])

    def test_does_not_split_decimal_amount_with_thousands_separator(self) -> None:
        self.assertEqual(
            split_claims("The fee is $1,000.50 for orders. Contact us."),
            ["The fee is $1,000.50 for orders.", "Contact us."],
        )

    def test_does_not_split_after_common_abbreviations(self) -> None:
        text = "Examples include e.g. express delivery. It takes approx. 2 days. Use i.e. this option. See details, etc. Contact support. Fees, etc. are not refundable."
        self.assertEqual(
            split_claims(text),
            [
                "Examples include e.g. express delivery.",
                "It takes approx. 2 days.",
                "Use i.e. this option.",
                "See details, etc.",
                "Contact support.",
                "Fees, etc. are not refundable.",
            ],
        )

    def test_strips_bullet_markers(self) -> None:
        self.assertEqual(
            split_claims("- First item.\n* Second item.\n1. Third item.\n• Fourth item.\n1) Fifth item."),
            ["First item.", "Second item.", "Third item.", "Fourth item.", "Fifth item."],
        )

    def test_joins_hard_wrapped_sentence_lines(self) -> None:
        self.assertEqual(
            split_claims("Customers may request a refund\nwithin 30 days of purchase."),
            ["Customers may request a refund within 30 days of purchase."],
        )

    def test_splits_bullet_list_without_terminal_periods(self) -> None:
        self.assertEqual(
            split_claims("- Refunds go to the original method\n- Shipping fees are not refundable"),
            ["Refunds go to the original method", "Shipping fees are not refundable"],
        )

    def test_drops_filler_and_keeps_claims(self) -> None:
        self.assertEqual(
            split_claims("Sure! Thanks for asking. Refunds are available. Let me know if you need anything else."),
            ["Refunds are available."],
        )

    def test_drops_only_exact_new_filler_phrases(self) -> None:
        self.assertEqual(
            split_claims("Hope this helps. Happy to help. Of course. Certainly. Of course, refunds are available."),
            ["Of course, refunds are available."],
        )

    def test_empty_input_has_no_claims(self) -> None:
        self.assertEqual(split_claims(" \n\t"), [])


class TokenizationTests(unittest.TestCase):
    def test_refund_forms_share_a_stem(self) -> None:
        self.assertEqual(tokenize("refund refunded refundable refunds"), ["refund"] * 4)

    def test_issue_and_issued_share_a_stem(self) -> None:
        self.assertEqual(tokenize("issue issued"), ["issu", "issu"])

    def test_process_forms_share_a_stem(self) -> None:
        self.assertEqual(tokenize("process processed processing processes"), ["process"] * 4)

    def test_submit_forms_share_a_stem(self) -> None:
        self.assertEqual(tokenize("submit submitted submitting"), ["submit"] * 3)

    def test_business_and_process_are_not_mangled(self) -> None:
        self.assertEqual(tokenize("business process"), ["business", "process"])

    def test_negation_and_numbers_survive(self) -> None:
        tokens = tokenize("not refundable within 30 days")
        self.assertIn("not", tokens)
        self.assertIn("30", tokens)


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reference_sentences = split_claims(
            (EXAMPLES_DIR / "reference.txt").read_text(encoding="utf-8")
        )

    def test_retrieves_expected_top_sentence_for_three_claims(self) -> None:
        expected = {
            "Customers may request a refund within 30 days of purchase.": self.reference_sentences[0],
            "Refunds go to the original payment method.": self.reference_sentences[1],
            "Shipping fees are refundable.": self.reference_sentences[2],
        }
        for claim, sentence in expected.items():
            with self.subTest(claim=claim):
                self.assertEqual(retrieve(claim, self.reference_sentences, top_k=1)[0][0], sentence)

    def test_in_between_claim_retrieves_first_policy_sentence_in_top_two(self) -> None:
        claim = (EXAMPLES_DIR / "answer_in_between.txt").read_text(encoding="utf-8")
        claim = split_claims(claim)[0]
        retrieved = retrieve(claim, self.reference_sentences, top_k=2)
        self.assertIn(self.reference_sentences[0], [sentence for sentence, _ in retrieved])

    def test_processed_claim_retrieves_unspecified_processing_evidence(self) -> None:
        # This passes only about 0.001 above the 0.30 threshold (score 0.3009); a reference or stemmer change could make it UNSUPPORTED.
        retrieved = retrieve("Refunds are processed within 48 hours.", self.reference_sentences, top_k=2)
        self.assertIn(self.reference_sentences[5], [sentence for sentence, _ in retrieved])


class FactExtractionTests(unittest.TestCase):
    def test_extracts_digit_facts_and_normalizes_commas(self) -> None:
        facts = extract_facts("30 days and 1000")
        self.assertEqual(len(facts), 2)
        self.assertTrue(_same_fact(facts[0], extract_facts("30 days")[0]))
        self.assertTrue(_same_fact(facts[1], extract_facts("1,000")[0]))
        self.assertTrue(_same_fact(extract_facts("1,000")[0], extract_facts("1000")[0]))
        self.assertEqual(extract_facts("thirty"), [])

    def test_money_and_percent_families(self) -> None:
        self.assertTrue(_same_fact(extract_facts("$50")[0], extract_facts("50 dollars")[0]))
        self.assertTrue(_same_fact(extract_facts("10%")[0], extract_facts("10 percent")[0]))
        self.assertNotEqual(extract_facts("$50")[0].family, extract_facts("50")[0].family)

    def test_time_unit_conversion(self) -> None:
        self.assertTrue(_same_fact(extract_facts("2 weeks")[0], extract_facts("14 days")[0]))
        self.assertTrue(_same_fact(extract_facts("48 hours")[0], extract_facts("2 days")[0]))

    def test_business_days_months_and_years_keep_separate_families(self) -> None:
        business_days = extract_facts("5 business days")[0]
        calendar_days = extract_facts("5 days")[0]
        months = extract_facts("12 months")[0]
        years = extract_facts("1 year")[0]
        self.assertNotEqual(business_days.family, calendar_days.family)
        self.assertNotEqual(months.family, years.family)
        self.assertFalse(_same_fact(months, years))


class FactMatchingTests(unittest.TestCase):
    def test_exact_facts_pair_before_leftover_conflicts(self) -> None:
        result = match_facts(extract_facts("30 days and 60 days"), extract_facts("60 days and 30 days"))
        self.assertEqual(result.conflicts, ())
        self.assertEqual(result.extras, ())

    def test_same_family_leftovers_conflict(self) -> None:
        result = match_facts(extract_facts("60 days"), extract_facts("30 days"))
        self.assertEqual(result.conflicts[0][0].display, "60 days")
        self.assertEqual(result.conflicts[0][1].display, "30 days")

    def test_unrelated_extra_fact_has_no_family_counterpart(self) -> None:
        result = match_facts(extract_facts("$50"), extract_facts("30 days"))
        self.assertEqual(result.conflicts, ())
        self.assertEqual(result.extras[0].display, "$50")


class NegationTests(unittest.TestCase):
    def test_negation_mismatch_contradicts_refundable_claim(self) -> None:
        reference = "Shipping fees are not refundable."
        result = check(reference, "Shipping fees are refundable.")[0]
        self.assertEqual(result.verdict, Verdict.CONTRADICTED)
        self.assertIn(reference, result.reason)

    def test_contraction_is_detected_from_raw_text(self) -> None:
        self.assertTrue(_negation_polarity("Shipping isn't refundable."))

    def test_not_specified_is_a_non_assertion(self) -> None:
        self.assertIsNone(_negation_polarity("Refund processing times are not specified."))
        reference = (EXAMPLES_DIR / "reference.txt").read_text(encoding="utf-8")
        result = check(reference, "Refunds are processed within 48 hours.")[0]
        self.assertEqual(result.verdict, Verdict.PARTIAL)
        self.assertEqual(result.reason, "the reference says this is not specified")


class EndToEndExampleTests(unittest.TestCase):
    def test_all_example_answers_match_expected_verdicts(self) -> None:
        reference = (EXAMPLES_DIR / "reference.txt").read_text(encoding="utf-8")
        expected = json.loads((EXAMPLES_DIR / "expected.json").read_text(encoding="utf-8"))
        for key, verdicts in expected.items():
            with self.subTest(example=key):
                answer = (EXAMPLES_DIR / f"answer_{key}.txt").read_text(encoding="utf-8")
                actual = [result.verdict.value for result in check(reference, answer)]
                self.assertEqual(actual, verdicts)

    def test_empty_answer_has_no_claims(self) -> None:
        self.assertEqual(check("Policy reference.", ""), [])

    def test_evidence_only_contains_qualifying_sentences(self) -> None:
        reference = (EXAMPLES_DIR / "reference.txt").read_text(encoding="utf-8")
        claim = (EXAMPLES_DIR / "answer_in_between.txt").read_text(encoding="utf-8")
        result = check(reference, claim)[0]
        self.assertEqual(result.evidence, (split_claims(reference)[0],))


# These extra probe claims were seen when the thresholds were chosen, so they are not an independent validation.
class ExtraProbeBehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reference = (EXAMPLES_DIR / "reference.txt").read_text(encoding="utf-8")

    def test_gift_card_claim_is_contradicted(self) -> None:
        self.assertEqual(check(self.reference, "Gift cards can be refunded.")[0].verdict, Verdict.CONTRADICTED)

    def test_hotline_claim_is_unsupported(self) -> None:
        self.assertEqual(
            check(self.reference, "Refunds can be requested by calling the 24-hour hotline.")[0].verdict,
            Verdict.UNSUPPORTED,
        )

    # KNOWN LIMITATION: weekends should conflict with Monday-through-Friday support, but only earns PARTIAL.
    def test_known_limitation_weekend_support_is_partial(self) -> None:
        self.assertEqual(check(self.reference, "Support is available on weekends.")[0].verdict, Verdict.PARTIAL)

    # KNOWN LIMITATION: confirm/confirmation are not stemmed together, so this valid paraphrase is missed.
    def test_known_limitation_confirmation_paraphrase_is_unsupported(self) -> None:
        self.assertEqual(
            check(self.reference, "You will receive an email confirming your request.")[0].verdict,
            Verdict.UNSUPPORTED,
        )

    # KNOWN LIMITATION: negation is checked only against top-1, so this blended claim misses the gift-card contradiction.
    def test_known_limitation_blended_gift_card_claim_is_partial(self) -> None:
        result = check(self.reference, "Gift cards are refundable within 30 days.")[0]
        self.assertEqual(result.verdict, Verdict.PARTIAL)
        self.assertEqual(
            result.reason,
            "claim words are spread across several reference sentences; none covers the whole claim",
        )


class CLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.script = EXAMPLES_DIR.parent / "policy_checker.py"
        cls.reference = EXAMPLES_DIR / "reference.txt"

    def run_main(self, argv: list[str]) -> tuple[int, str, str]:
        stdout, stderr = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            exit_code = main(argv)
        return exit_code, stdout.getvalue(), stderr.getvalue()

    def test_supported_and_unsupported_exit_codes(self) -> None:
        supported = EXAMPLES_DIR / "answer_supported.txt"
        unsupported = EXAMPLES_DIR / "answer_unsupported.txt"
        self.assertEqual(self.run_main(["--reference", str(self.reference), "--answer", str(supported)])[0], 0)
        code, stdout, _ = self.run_main(["--reference", str(self.reference), "--answer", str(unsupported)])
        self.assertEqual(code, 1)
        self.assertIn("Closest reference sentence (not supporting):", stdout)
        self.assertIn("Summary: 1 claim:", stdout)

    def test_empty_answer_returns_one_and_prints_message(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            empty_answer = Path(temporary) / "empty.txt"
            empty_answer.write_text(" \n", encoding="utf-8")
            code, stdout, _ = self.run_main(["--reference", str(self.reference), "--answer", str(empty_answer)])
        self.assertEqual(code, 1)
        self.assertIn("No claims found in the answer.", stdout)

    def test_missing_file_returns_two_and_one_line_error(self) -> None:
        missing = EXAMPLES_DIR / "missing-reference.txt"
        answer = EXAMPLES_DIR / "answer_supported.txt"
        code, stdout, stderr = self.run_main(["--reference", str(missing), "--answer", str(answer)])
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertEqual(len(stderr.strip().splitlines()), 1)

    def test_bom_in_answer_file_is_removed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            answer_path = Path(temporary) / "answer.txt"
            answer_path.write_text("\ufeffCustomers may request a refund within 30 days of purchase.", encoding="utf-8")
            code, stdout, _ = self.run_main(
                ["--reference", str(self.reference), "--answer", str(answer_path), "--json"]
            )
        self.assertEqual(code, 0)
        self.assertNotIn("\ufeff", json.loads(stdout)["results"][0]["claim"])

    def test_empty_reference_returns_two_with_error(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            reference_path = Path(temporary) / "empty-reference.txt"
            reference_path.write_text(" \n", encoding="utf-8")
            code, stdout, stderr = self.run_main(
                ["--reference", str(reference_path), "--answer", str(EXAMPLES_DIR / "answer_supported.txt")]
            )
        self.assertEqual(code, 2)
        self.assertEqual(stdout, "")
        self.assertEqual(stderr.strip(), "Error: reference contains no sentences")

    def test_json_is_parseable_and_summary_matches_results(self) -> None:
        answer = EXAMPLES_DIR / "answer_supported.txt"
        code, stdout, stderr = self.run_main(
            ["--reference", str(self.reference), "--answer", str(answer), "--json"]
        )
        payload = json.loads(stdout)
        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")
        self.assertEqual(set(payload), {"results", "summary"})
        self.assertEqual(
            set(payload["results"][0]),
            {"claim", "verdict", "evidence", "relevance_score", "reason"},
        )
        self.assertEqual(
            set(payload["summary"]),
            {"total", "SUPPORTED", "PARTIAL", "UNSUPPORTED", "CONTRADICTED"},
        )
        self.assertEqual(payload["summary"]["total"], len(payload["results"]))
        self.assertEqual(sum(payload["summary"][verdict.value] for verdict in Verdict), len(payload["results"]))
        direct_results = check(
            self.reference.read_text(encoding="utf-8"),
            answer.read_text(encoding="utf-8"),
        )
        self.assertEqual(
            [item["relevance_score"] for item in payload["results"]],
            [round(result.relevance_score, 3) for result in direct_results],
        )

    def test_demo_matches_all_examples(self) -> None:
        code, stdout, stderr = self.run_main(["--demo"])
        self.assertEqual(code, 0)
        self.assertEqual(stderr, "")
        self.assertEqual(sum(line == "MATCH" for line in stdout.splitlines()), 5)
        self.assertNotIn("MISMATCH", stdout)
        self.assertIn("MATCH\n\nClaim 1", stdout)

    def test_demo_mismatch_returns_one(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            demo_dir = Path(temporary)
            shutil.copyfile(EXAMPLES_DIR / "reference.txt", demo_dir / "reference.txt")
            shutil.copyfile(EXAMPLES_DIR / "answer_supported.txt", demo_dir / "answer_case.txt")
            (demo_dir / "expected.json").write_text('{"case": ["UNSUPPORTED"]}', encoding="utf-8")
            stdout = StringIO()
            with patch("policy_checker.EXAMPLES_DIR", demo_dir), redirect_stdout(stdout):
                code = main(["--demo"])
        self.assertEqual(code, 1)
        self.assertIn("MISMATCH", stdout.getvalue())

    def test_demo_works_from_a_different_working_directory(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            completed = subprocess.run(
                [sys.executable, str(self.script), "--demo"],
                cwd=temporary,
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("MATCH", completed.stdout)


if __name__ == "__main__":
    unittest.main()
