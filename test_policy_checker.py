"""Starter tests for the policy checker; behavior tests are added by stage."""

import unittest
from dataclasses import FrozenInstanceError
import json

from policy_checker import EXAMPLES_DIR, ClaimResult, Verdict, split_claims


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

    def test_does_not_split_after_common_abbreviations(self) -> None:
        text = "Examples include e.g. express delivery. It takes approx. 2 days. Use i.e. this option. See details, etc. Contact support."
        self.assertEqual(
            split_claims(text),
            [
                "Examples include e.g. express delivery.",
                "It takes approx. 2 days.",
                "Use i.e. this option.",
                "See details, etc. Contact support.",
            ],
        )

    def test_strips_bullet_markers(self) -> None:
        self.assertEqual(
            split_claims("- First item.\n* Second item.\n1. Third item."),
            ["First item.", "Second item.", "Third item."],
        )

    def test_drops_filler_and_keeps_claims(self) -> None:
        self.assertEqual(
            split_claims("Sure! Thanks for asking. Refunds are available. Let me know if you need anything else."),
            ["Refunds are available."],
        )

    def test_empty_input_has_no_claims(self) -> None:
        self.assertEqual(split_claims(" \n\t"), [])


if __name__ == "__main__":
    unittest.main()
