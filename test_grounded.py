import json
import unittest
from pathlib import Path

import grounded
from grounded import CONTRADICTED, NON_CLAIM, OFF_TOPIC, PARTIAL, SUPPORTED, UNSUPPORTED, check

HERE = Path(__file__).parent
POLICY = (HERE / "policy.txt").read_text()


def verdicts(answer, question=None, reference=POLICY):
    return [c.verdict for c in check(reference, answer, question).claims if c.verdict != NON_CLAIM]


class BundledCases(unittest.TestCase):
    """cases.json holds the supported / unsupported / in-between / contradicts / off-topic / omission examples."""

    def test_all_cases_match_expectations(self):
        self.assertEqual(grounded.run_cases(HERE / "cases.json", verbose=False), 0)

    def test_each_case_reported_separately(self):
        spec = json.loads((HERE / "cases.json").read_text())
        for case in spec["cases"]:
            with self.subTest(case["name"]):
                self.assertEqual(
                    verdicts(case["answer"], case.get("question"), case.get("reference", POLICY)),
                    case["expected"],
                )


class Behaviour(unittest.TestCase):
    def test_number_mismatch_is_contradiction_not_near_match(self):
        self.assertEqual(verdicts("Items may be returned within 60 days of delivery for a full refund."),
                         [CONTRADICTED])

    def test_number_words_equal_digits(self):
        self.assertEqual(verdicts("Items may be returned within thirty days of delivery for a full refund."),
                         [SUPPORTED])

    def test_values_inside_reference_range_are_supported(self):
        reference = "Refunds are processed within 5-7 business days."
        self.assertEqual(check(reference, reference).claims[0].verdict, SUPPORTED)
        for answer in (
            "Refunds are processed within 5 business days.",
            "Refunds are processed within 6 business days.",
            "Refunds are processed within 7 business days.",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(check(reference, answer).claims[0].verdict, SUPPORTED)

    def test_worded_reference_range_is_supported(self):
        reference = "Refunds are processed within 5 to 7 business days."
        self.assertEqual(
            check(reference, "Refunds are processed within 6 business days.").claims[0].verdict,
            SUPPORTED,
        )
        self.assertEqual(
            check(reference, "Refunds are processed within 10 business days.").claims[0].verdict,
            CONTRADICTED,
        )

    def test_values_outside_reference_range_are_contradicted(self):
        reference = "Refunds are processed within 5-7 business days."
        for answer in (
            "Refunds are processed within 3 business days.",
            "Refunds are processed within 10 business days.",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(check(reference, answer).claims[0].verdict, CONTRADICTED)

    def test_broader_customer_scope_is_partial(self):
        reference = "US customers receive free return shipping."
        self.assertEqual(
            check(reference, "All customers receive free return shipping.").claims[0].verdict,
            PARTIAL,
        )

    def test_supported_scope_and_omission_are_separate(self):
        reference = "US customers receive free return shipping."
        self.assertEqual(
            check(reference, "US customers receive free return shipping.").claims[0].verdict,
            SUPPORTED,
        )
        policy_reference = "Items may be returned within 30 days of delivery for a full refund. " \
                           "Items must be unused and in their original packaging."
        report = check(policy_reference, "Items may be returned within 30 days.",
                       "Can I return an item?")
        self.assertEqual(report.claims[0].verdict, SUPPORTED)
        self.assertTrue(any("unused" in item["fact"] for item in report.omissions))

        self.assertEqual(
            check("All customers receive free return shipping.",
                  "US customers receive free return shipping.").claims[0].verdict,
            SUPPORTED,
        )
        self.assertEqual(
            check("US customers receive free return shipping.",
                  "Every customer in the US receives free return shipping.").claims[0].verdict,
            SUPPORTED,
        )

    def test_sale_item_negation_keeps_subject_across_but_not(self):
        reference = "Sale items can be exchanged but not refunded."
        self.assertEqual(check(reference, "Sale items can be refunded.").claims[0].verdict,
                         CONTRADICTED)
        self.assertEqual(check(reference, "Sale items can be exchanged.").claims[0].verdict,
                         SUPPORTED)

    def test_subject_is_carried_to_contrastive_action_clause(self):
        reference = "Sale items can be exchanged but not refunded."
        answer = "Sale items cannot be exchanged but can be refunded."
        self.assertEqual(
            [claim.verdict for claim in check(reference, answer).claims],
            [CONTRADICTED, CONTRADICTED],
        )

        other_subject_reference = "Products can be exchanged but not refunded."
        other_subject_answer = "Products cannot be exchanged but can be refunded."
        self.assertEqual(
            [claim.verdict for claim in check(other_subject_reference, other_subject_answer).claims],
            [CONTRADICTED, CONTRADICTED],
        )

    def test_contact_role_reversal_is_not_supported(self):
        reference = "Customers can contact support."
        examples = (
            ("Customers contact support.", SUPPORTED),
            ("Support contacts customers.", UNSUPPORTED),
            ("Customers can contact support.", SUPPORTED),
            ("Support can contact customers.", UNSUPPORTED),
        )
        for answer, expected in examples:
            with self.subTest(answer=answer):
                self.assertEqual(check(reference, answer).claims[0].verdict, expected)

    def test_within_and_after_conflict_in_both_directions(self):
        within_reference = "Customers can return items within 30 days."
        self.assertEqual(
            check(within_reference, "Customers can return items after 30 days.").claims[0].verdict,
            CONTRADICTED,
        )
        after_reference = "Customers can return items after 30 days."
        self.assertEqual(
            check(after_reference, "Customers can return items within 30 days.").claims[0].verdict,
            CONTRADICTED,
        )
        self.assertEqual(
            check(within_reference, "Customers can return items within 30 days.").claims[0].verdict,
            SUPPORTED,
        )
        self.assertEqual(
            check(within_reference, "Customers can return items before 30 days.").claims[0].verdict,
            SUPPORTED,
        )

    def test_negation_flip_is_contradiction(self):
        self.assertEqual(verdicts("Digital goods are refundable."), [CONTRADICTED])

    def test_negation_contradiction_reason_has_correct_direction(self):
        report = check("Sale items cannot be refunded.", "Sale items can be refunded.")
        self.assertEqual(report.claims[0].verdict, CONTRADICTED)
        self.assertEqual(
            report.claims[0].reason,
            "the claim asserts what the reference explicitly denies",
        )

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
