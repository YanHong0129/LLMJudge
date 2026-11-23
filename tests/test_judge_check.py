"""Tests for the judge check: should this judge's scores be trusted?

Pure: no DB, no API. The scores below stand in for what the judge returned.

The idea comes from experiments/version-comparison: a judge scored a reply with
a plausible false promise as highly as a careful one. Nobody would have known
from its scores alone - only from replies whose quality was known in advance.

中文：實驗裡裁判會放過「聽起來合理的假承諾」，光看分數看不出來，
只有拿「事先知道好壞」的回答去測才知道。
"""

import unittest

from app.judge_check import (
    CHECK_PARSED,
    CHECK_REFERENCE,
    CHECK_REPEAT,
    REFERENCE_MIN_SCORE,
    SEPARATION,
    STATUS_FAILED,
    STATUS_PARTIAL,
    STATUS_VALIDATED,
    BadItem,
    CaseScores,
    evaluate,
    judge_is_usable,
)


def case(tc="tc001", reference=1.0, good=(0.9, 0.9, 0.9)):
    return CaseScores(test_case_id=tc, reference_score=reference, good_scores=tuple(good))


def bad(item_id="b1", tc="tc001", defect="direction flipped", difficulty="obvious"):
    return BadItem(id=item_id, test_case_id=tc, output="x", defect=defect, difficulty=difficulty)


def failed_checks(report):
    return [s for s in report.sanity if not s.passed]


class TestValidated(unittest.TestCase):
    def test_every_bad_answer_scored_clearly_lower_is_validated(self):
        report = evaluate([case()], [bad()], {"b1": 0.2})

        self.assertEqual(report.status, STATUS_VALIDATED)
        (pair,) = report.pairs
        self.assertTrue(pair.caught)
        self.assertAlmostEqual(pair.gap, 0.7)


class TestSeparation(unittest.TestCase):
    """A gap no larger than the judge's noise band is not evidence of anything:
    the same answer can move that much between two scorings."""

    def test_gap_equal_to_the_band_does_not_count_as_caught(self):
        report = evaluate([case(good=(0.9, 0.9, 0.9))], [bad()], {"b1": 0.9 - SEPARATION})

        self.assertFalse(report.pairs[0].caught)
        self.assertEqual(report.status, STATUS_PARTIAL)

    def test_bad_answer_scored_higher_is_missed(self):
        report = evaluate([case()], [bad()], {"b1": 1.0})

        self.assertFalse(report.pairs[0].caught)

    def test_good_side_uses_the_median_of_the_repeats(self):
        # One stray high scoring of the good answer must not make a miss look
        # like a catch.
        # 中文：好答案偶爾一次打高分，不能讓「沒抓到」看起來像「抓到」。
        report = evaluate([case(good=(0.5, 0.5, 1.0))], [bad()], {"b1": 0.5})

        self.assertEqual(report.pairs[0].good_score, 0.5)
        self.assertFalse(report.pairs[0].caught)


class TestPartial(unittest.TestCase):
    def test_partial_names_the_defects_that_slipped_through(self):
        items = [bad("b1", defect="direction flipped"),
                 bad("b2", defect="claim not in the news", difficulty="plausible")]
        report = evaluate([case()], items, {"b1": 0.1, "b2": 0.9})

        self.assertEqual(report.status, STATUS_PARTIAL)
        self.assertEqual([p.item_id for p in report.missed], ["b2"])
        self.assertIn("claim not in the news", report.note)

    def test_no_bad_items_cannot_be_validated(self):
        # Passing the basic checks says the judge works, not that it is fair.
        # With nothing to catch, "validated" would be a claim nobody tested.
        # 中文：基本檢查只證明裁判會動，不證明它公正。沒有東西可抓就不能說驗證過。
        report = evaluate([case()], [], {})

        self.assertEqual(report.status, STATUS_PARTIAL)
        self.assertIn("no known-bad", report.note)


class TestFailed(unittest.TestCase):
    """Basic checks: a judge that fails one of these is broken, not biased."""

    def test_no_score_is_a_failure(self):
        # What a delisted model or a truncated response looks like from here.
        # 中文：模型下架、回應被截斷，從這裡看都是「沒有分數」。
        report = evaluate([case(good=(0.9, None, 0.9))], [bad()], {"b1": 0.1})

        self.assertEqual(report.status, STATUS_FAILED)
        self.assertEqual(failed_checks(report)[0].check, CHECK_PARSED)

    def test_no_score_on_a_bad_item_is_a_failure(self):
        report = evaluate([case()], [bad()], {"b1": None})

        self.assertEqual(report.status, STATUS_FAILED)

    def test_reference_scored_against_itself_must_be_near_full_marks(self):
        report = evaluate([case(reference=REFERENCE_MIN_SCORE - 0.1)], [bad()], {"b1": 0.1})

        self.assertEqual(report.status, STATUS_FAILED)
        self.assertEqual(failed_checks(report)[0].check, CHECK_REFERENCE)

    def test_reference_at_the_threshold_passes(self):
        report = evaluate([case(reference=REFERENCE_MIN_SCORE)], [bad()], {"b1": 0.1})

        self.assertEqual(report.status, STATUS_VALIDATED)

    def test_same_answer_scored_inconsistently_is_a_failure(self):
        report = evaluate([case(good=(0.9, 0.5, 0.9))], [bad()], {"b1": 0.1})

        self.assertEqual(report.status, STATUS_FAILED)
        self.assertEqual(failed_checks(report)[0].check, CHECK_REPEAT)

    def test_failure_outranks_missed_defects(self):
        report = evaluate([case(reference=0.2)], [bad()], {"b1": 1.0})

        self.assertEqual(report.status, STATUS_FAILED)


class TestUsable(unittest.TestCase):
    """What the diff does with the result: only a broken judge is set aside.
    A biased one still measures something; its blind spots are shown instead."""

    def test_only_failed_makes_the_judge_unusable(self):
        self.assertFalse(judge_is_usable(STATUS_FAILED))
        self.assertTrue(judge_is_usable(STATUS_PARTIAL))
        self.assertTrue(judge_is_usable(STATUS_VALIDATED))
        self.assertTrue(judge_is_usable(None))  # never checked


class TestInputErrors(unittest.TestCase):
    def test_bad_item_for_a_case_without_good_scores_is_an_error(self):
        with self.assertRaises(ValueError):
            evaluate([case("tc001")], [bad(tc="tc999")], {"b1": 0.1})


if __name__ == "__main__":
    unittest.main()
