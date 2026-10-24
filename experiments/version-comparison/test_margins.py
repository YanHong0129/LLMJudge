"""Tests for margins.py: the logprob section of the report.

Run:  python3 -m unittest test_margins   (from this directory)
"""

import math
import unittest

import labels
import margins


def call(version, case_id, repeat, gold, top, temperature=0.7, output=None):
    return {"version": version, "case_id": case_id, "repeat": repeat,
            "gold_label": gold, "status": "ok",
            "raw_output": output if output is not None else top[0][0],
            "request": {"temperature": temperature},
            "first_token_logprobs": {"token": top[0][0], "logprob": top[0][1], "top": top}}


def top(gold_lp, wrong_lp, floor=-30.0):
    """A top list where `refund` is gold and `billing` the strongest wrong label."""
    return [["refund", gold_lp], ["billing", wrong_lp], ["#", floor]]


class CallScoresTest(unittest.TestCase):
    def test_both_scores_of_one_call(self):
        s = margins.call_scores(call("v1", "a", 1, "refund", top(-1e-5, -12.0)))
        self.assertEqual(s.status, labels.LP_OK)
        self.assertAlmostEqual(s.margin.value, 12.0 - 1e-5)
        self.assertAlmostEqual(s.p_wrong.value, math.log10(1 - math.exp(-1e-5)), places=6)

    def test_rows_that_fail_the_check_get_no_scores(self):
        missing = call("v1", "a", 1, "refund", top(0.0, -12.0))
        missing["first_token_logprobs"] = None
        mismatch = call("v1", "a", 1, "refund", top(0.0, -12.0), output="technical")
        for row, status in ((missing, labels.LP_MISSING), (mismatch, labels.LP_MISMATCH)):
            s = margins.call_scores(row)
            self.assertEqual(s.status, status)
            self.assertIsNone(s.margin)
            self.assertIsNone(s.p_wrong)


class CaseSummaryTest(unittest.TestCase):
    def test_median_spread_and_bounded_count(self):
        values = [labels.Bounded(v, labels.EXACT) for v in (10.0, 12.0, 11.0)]
        s = margins.summarise(values)
        self.assertEqual(s.n, 3)
        self.assertAlmostEqual(s.median, 11.0)
        self.assertAlmostEqual(s.spread, 2.0)
        self.assertEqual(s.n_bounded, 0)

    def test_bounded_values_are_counted(self):
        s = margins.summarise([labels.Bounded(25.0, labels.AT_LEAST)])
        self.assertEqual(s.n_bounded, 1)

    def test_no_values(self):
        self.assertIsNone(margins.summarise([]))


class CompareTest(unittest.TestCase):
    """A difference only counts if it is larger than the noisier side's own
    spread - the rule of effective_deadbands in app/regression.py - and only
    if neither side is a bound."""

    def _s(self, med, spread, bounded=0):
        return margins.Summary(n=5, median=med, spread=spread, n_bounded=bounded)

    def test_higher_is_better_for_margin(self):
        self.assertEqual(margins.compare(self._s(10, 1), self._s(13, 2), higher_is_better=True),
                         margins.V2_BETTER)
        self.assertEqual(margins.compare(self._s(10, 1), self._s(7, 0.5), higher_is_better=True),
                         margins.V2_WORSE)
        self.assertEqual(margins.compare(self._s(10, 3), self._s(12, 1), higher_is_better=True),
                         margins.WITHIN_NOISE)

    def test_lower_is_better_for_p_wrong(self):
        self.assertEqual(margins.compare(self._s(-5, 0.1), self._s(-6, 0.1), higher_is_better=False),
                         margins.V2_BETTER)

    def test_zero_noise_still_needs_a_nonzero_difference(self):
        self.assertEqual(margins.compare(self._s(10, 0), self._s(10, 0), higher_is_better=True),
                         margins.WITHIN_NOISE)

    def test_any_bound_makes_the_comparison_undetermined(self):
        # The pilot's b01: v1 >= 24.69, v2 >= 23.72. Neither is smaller.
        # 中文：兩邊都只有下限時，比不出大小。
        self.assertEqual(
            margins.compare(self._s(24.69, 0, bounded=1), self._s(23.72, 0, bounded=1),
                            higher_is_better=True),
            margins.UNDETERMINED)

    def test_missing_side(self):
        self.assertEqual(margins.compare(None, self._s(1, 0), higher_is_better=True),
                         margins.UNDETERMINED)


class SameTopListsTest(unittest.TestCase):
    def test_identical_and_different(self):
        a = call("v1", "a", 1, "refund", top(0.0, -12.0))
        b = call("v1", "a", 2, "refund", top(0.0, -12.0))
        c = call("v1", "a", 3, "refund", top(0.0, -12.4))
        self.assertTrue(margins.same_top_lists([a, b]))
        self.assertFalse(margins.same_top_lists([a, b, c]))


class TemperatureCheckTest(unittest.TestCase):
    """If the provider returns logprobs AFTER applying temperature, a margin
    measured at T=1.0 is T_low/T_high times the one at T=0.7. If it returns
    the raw distribution, the two are equal."""

    def test_ratio_of_margins(self):
        low = [call("v1", "a", 1, "refund", top(0.0, -14.0), temperature=0.7)]
        high_raw = [call("v1", "a", 1, "refund", top(0.0, -14.0), temperature=1.0)]
        high_scaled = [call("v1", "a", 1, "refund", top(0.0, -9.8), temperature=1.0)]
        (r,) = margins.temperature_check(low, high_raw)
        self.assertAlmostEqual(r["ratio"], 1.0)
        (r,) = margins.temperature_check(low, high_scaled)
        self.assertAlmostEqual(r["ratio"], 0.7)
        self.assertAlmostEqual(r["ratio_if_scaled"], 0.7)

    def test_rows_failing_the_check_are_skipped(self):
        low = [call("v1", "a", 1, "refund", top(0.0, -14.0), output="technical")]
        high = [call("v1", "a", 1, "refund", top(0.0, -14.0), temperature=1.0)]
        self.assertEqual(margins.temperature_check(low, high), [])


if __name__ == "__main__":
    unittest.main()
