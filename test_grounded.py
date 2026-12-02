import json
import unittest
from pathlib import Path

import grounded
from grounded import CONTRADICTED, NON_CLAIM, OFF_TOPIC, PARTIAL, SUPPORTED, UNSUPPORTED, check

HERE = Path(__file__).parent
POLICY = (HERE / "policy.txt").read_text()


def verdicts(answer, question=None):
    return [c.verdict for c in check(POLICY, answer, question).claims if c.verdict != NON_CLAIM]


class BundledCases(unittest.TestCase):
    """cases.json holds the supported / unsupported / in-between / contradicts / off-topic / omission examples."""

    def test_all_cases_match_expectations(self):
        self.assertEqual(grounded.run_cases(HERE / "cases.json", verbose=False), 0)

    def test_each_case_reported_separately(self):
        spec = json.loads((HERE / "cases.json").read_text())
        for case in spec["cases"]:
            with self.subTest(case["name"]):
                self.assertEqual(verdicts(case["answer"], case.get("question")), case["expected"])


class Behaviour(unittest.TestCase):
    def test_number_mismatch_is_contradiction_not_near_match(self):
        self.assertEqual(verdicts("Items may be returned within 60 days of delivery for a full refund."),
                         [CONTRADICTED])

    def test_number_words_equal_digits(self):
        self.assertEqual(verdicts("Items may be returned within thirty days of delivery for a full refund."),
                         [SUPPORTED])

    def test_negation_flip_is_contradiction(self):
        self.assertEqual(verdicts("Digital goods are refundable."), [CONTRADICTED])

    def test_correct_negation_is_supported(self):
        self.assertEqual(verdicts("Digital goods are not refundable."), [SUPPORTED])

    def test_invented_number_is_not_supported(self):
        self.assertIn(verdicts("Return shipping costs $5 for customers in the United States.")[0],
                      (PARTIAL, UNSUPPORTED, CONTRADICTED))

    def test_chitchat_is_not_a_claim(self):
        self.assertEqual(verdicts("Thanks for reaching out! Hope this helps."), [])

    def test_mixed_answer_is_split_per_claim(self):
        # "ship" overlaps the shipping clause, so this is UNSUPPORTED rather than OFF_TOPIC,
        # but crucially not PARTIAL: one shared word is not support.
        self.assertEqual(verdicts("Items can be returned within 30 days for a full refund, and we ship to Mars."),
                         [SUPPORTED, UNSUPPORTED])

    def test_unrelated_sentence_is_off_topic(self):
        self.assertEqual(verdicts("Our CEO enjoys hiking in Paris."), [OFF_TOPIC])

    def test_no_omission_flags_without_question(self):
        self.assertEqual(check(POLICY, "Items can be returned within 30 days.").omissions, [])

    def test_omission_flag_with_question(self):
        rep = check(POLICY, "Yes, return it within 30 days for a full refund.", "Can I return an item?")
        self.assertTrue(any("unused" in o["fact"] for o in rep.omissions))


if __name__ == "__main__":
    unittest.main()
