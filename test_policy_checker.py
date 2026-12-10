"""Starter tests for the policy checker; behavior tests are added by stage."""

import unittest
from dataclasses import FrozenInstanceError

from policy_checker import ClaimResult, Verdict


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


if __name__ == "__main__":
    unittest.main()
