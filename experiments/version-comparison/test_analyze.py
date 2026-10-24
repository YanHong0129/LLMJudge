"""Tests for analyze.py - every number that ends up in RESULTS.md.

Small hand-built data, so each expected value can be checked by hand.
中文：用手做的小資料，每個預期值都能用手算驗證。

Run:  python3 -m unittest test_analyze   (from this directory)
"""

import unittest

import analyze


def row(version, case_id, repeat, label, gold, status="ok", lenient=None):
    return {
        "version": version, "case_id": case_id, "repeat": repeat,
        "gold_label": gold, "status": status,
        "label_strict": label if status == "ok" else None,
        "label_lenient": lenient if lenient is not None else label,
        "raw_output": label,
    }


class LatestRowsTest(unittest.TestCase):
    def test_answered_row_wins_over_earlier_api_error(self):
        rows = [
            row("v1", "a", 1, None, "refund", status="api_error"),
            row("v1", "a", 1, "refund", "refund"),
        ]
        latest = analyze.answered_calls(rows)
        self.assertEqual(latest[("v1", "a", 1)]["label_strict"], "refund")

    def test_key_with_only_api_errors_is_absent(self):
        rows = [row("v1", "a", 1, None, "refund", status="api_error")]
        self.assertEqual(analyze.answered_calls(rows), {})


class RoundAccuracyTest(unittest.TestCase):
    """A round is the r-th answer for every case. Parse failures count as
    wrong; a missing call is not measured, so it is reported, not counted."""

    def test_accuracy_per_round(self):
        calls = analyze.answered_calls([
            row("v1", "a", 1, "refund", "refund"),
            row("v1", "b", 1, "billing", "technical"),
            row("v1", "a", 2, "refund", "refund"),
            row("v1", "b", 2, "technical", "technical"),
        ])
        rounds = analyze.round_accuracy(calls, "v1", ["a", "b"], repeats=2)
        self.assertEqual([r.correct for r in rounds], [1, 2])
        self.assertEqual([r.measured for r in rounds], [2, 2])
        self.assertEqual([r.accuracy for r in rounds], [0.5, 1.0])

    def test_parse_failure_counts_as_wrong_but_is_counted_separately(self):
        calls = analyze.answered_calls([row("v1", "a", 1, None, "refund")])
        (r,) = analyze.round_accuracy(calls, "v1", ["a"], repeats=1)
        self.assertEqual((r.correct, r.measured, r.parse_failed), (0, 1, 1))

    def test_missing_call_is_not_measured(self):
        calls = analyze.answered_calls([row("v1", "a", 1, "refund", "refund")])
        (r,) = analyze.round_accuracy(calls, "v1", ["a", "b"], repeats=1)
        self.assertEqual((r.correct, r.measured), (1, 1))

    def test_lenient_accuracy(self):
        calls = analyze.answered_calls(
            [row("v1", "a", 1, None, "refund", lenient="refund")])
        (r,) = analyze.round_accuracy(calls, "v1", ["a"], repeats=1)
        self.assertEqual((r.correct, r.correct_lenient), (0, 1))


class CrossRoundTest(unittest.TestCase):
    def test_all_pairings_of_rounds(self):
        diffs = analyze.cross_round_diffs([0.8, 0.9], [0.85, 1.0])
        self.assertEqual(sorted(round(d, 4) for d in diffs),
                         [-0.05, 0.05, 0.1, 0.2])


class FlipRateTest(unittest.TestCase):
    """Decision 5(a): average over every pairing of one round from each side."""

    def test_negative_and_positive_flips_between_versions(self):
        # case a: v1 always right, v2 always wrong  -> negative flip every pair
        # case b: v1 always wrong, v2 always right  -> positive flip every pair
        v1 = [{"a": True, "b": False}, {"a": True, "b": False}]
        v2 = [{"a": False, "b": True}, {"a": False, "b": True}]
        neg, pos = analyze.flip_rates(v1, v2)
        self.assertEqual((neg, pos), (0.5, 0.5))

    def test_within_version_baseline_skips_a_round_against_itself(self):
        # Two rounds; case a flips between them. Comparing round 1 with
        # itself would add a fake zero, so only the 2 ordered pairs count.
        v1 = [{"a": True}, {"a": False}]
        neg, pos = analyze.flip_rates(v1, v1, same_version=True)
        self.assertEqual((neg, pos), (0.5, 0.5))

    def test_unmeasured_case_is_left_out_of_that_pair(self):
        v1 = [{"a": True, "b": True}]
        v2 = [{"a": False}]
        neg, _ = analyze.flip_rates(v1, v2)
        self.assertEqual(neg, 1.0)


class CaseStateTest(unittest.TestCase):
    """Decision 5(b): >=4/5 -> <=1/5 is broken, the reverse is fixed."""

    def test_states(self):
        self.assertEqual(analyze.case_state(5, 0, 5), analyze.BROKEN)
        self.assertEqual(analyze.case_state(4, 1, 5), analyze.BROKEN)
        self.assertEqual(analyze.case_state(1, 4, 5), analyze.FIXED)
        self.assertEqual(analyze.case_state(5, 5, 5), analyze.STABLE_RIGHT)
        self.assertEqual(analyze.case_state(4, 5, 5), analyze.STABLE_RIGHT)
        self.assertEqual(analyze.case_state(0, 1, 5), analyze.STABLE_WRONG)
        # 3/5 -> 2/5 is one answer's difference: unstable, not a flip.
        self.assertEqual(analyze.case_state(3, 2, 5), analyze.UNSTABLE)
        self.assertEqual(analyze.case_state(5, 3, 5), analyze.UNSTABLE)

    def test_incomplete_case_is_not_judged(self):
        self.assertEqual(analyze.case_state(4, 1, 4), analyze.INCOMPLETE)


class StabilityTest(unittest.TestCase):
    def test_most_common_answer_count(self):
        self.assertEqual(analyze.stability(["refund"] * 5), 5)
        self.assertEqual(analyze.stability(["refund", "refund", "billing",
                                            None, "refund"]), 3)

    def test_parse_failures_agree_with_each_other(self):
        # Five unparseable answers are consistent - consistently unusable.
        self.assertEqual(analyze.stability([None] * 5), 5)


class CaseGroupsTest(unittest.TestCase):
    """Report tables group by `type` when every case has one (the hard set),
    otherwise by `difficulty` (the original set), in order of first appearance."""

    def test_original_set_groups_by_difficulty(self):
        cases = [{"difficulty": "clear"}, {"difficulty": "careful"}, {"difficulty": "clear"}]
        self.assertEqual(analyze.case_groups(cases), ("difficulty", ["clear", "careful"]))

    def test_hard_set_groups_by_type(self):
        cases = [{"difficulty": "hard", "type": "thread"},
                 {"difficulty": "hard", "type": "multi"},
                 {"difficulty": "hard", "type": "thread"}]
        self.assertEqual(analyze.case_groups(cases), ("type", ["thread", "multi"]))


class PairedStandardErrorTest(unittest.TestCase):
    def test_mean_and_standard_error_of_per_case_differences(self):
        # differences 0.2, 0.0, -0.2 -> mean 0, sample sd 0.2, se 0.2/sqrt(3)
        mean, se = analyze.paired_difference([0.6, 1.0, 0.8], [0.8, 1.0, 0.6])
        self.assertAlmostEqual(mean, 0.0)
        self.assertAlmostEqual(se, 0.2 / 3 ** 0.5)

    def test_identical_versions_have_zero_error(self):
        self.assertEqual(analyze.paired_difference([1.0, 0.0], [1.0, 0.0]),
                         (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
