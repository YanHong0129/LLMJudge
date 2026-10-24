"""Tests for labels.py: turning the first token's top-20 logprobs into a margin.

The numbers mirror the probe call on 2026-10-23 (v1, case r05):
    'refund' -0.0, ' refund' -14.188, 'technical' -17.062, 'billing' -20.125
中文：數字取自 10/23 的試探呼叫，方便對照。

Run:  python3 -m unittest test_labels   (from this directory)
"""

import math
import unittest

import labels

PROBE_TOP = [["refund", -0.0], [" refund", -14.188], ["#", -15.75],
             ["technical", -17.062], ["billing", -20.125], ["ref", -20.125],
             ["Refund", -21.766], ["refundable", -22.242]]


class LabelLogprobsTest(unittest.TestCase):
    def test_spellings_of_one_label_are_added_together(self):
        # 'refund', ' refund' and 'Refund' all parse to refund under the strict
        # parser, so their probabilities belong to the same label.
        # 中文：嚴格解析會把這三種寫法都當成 refund，所以機率要加在一起。
        lps, _ = labels.label_logprobs(PROBE_TOP)
        expected = math.log(math.exp(-0.0) + math.exp(-14.188) + math.exp(-21.766))
        self.assertAlmostEqual(lps["refund"], expected)

    def test_partial_and_longer_words_are_not_labels(self):
        # 'ref' and 'refundable' would not parse as refund, so they are ignored.
        lps, _ = labels.label_logprobs([["ref", -1.0], ["refundable", -2.0]])
        self.assertEqual(lps, {})

    def test_labels_outside_the_top_list_are_absent(self):
        lps, _ = labels.label_logprobs(PROBE_TOP)
        self.assertNotIn("other", lps)

    def test_floor_is_the_lowest_logprob_returned(self):
        _, floor = labels.label_logprobs(PROBE_TOP)
        self.assertEqual(floor, -22.242)

    def test_empty_list(self):
        self.assertEqual(labels.label_logprobs([]), ({}, None))


class MarginTest(unittest.TestCase):
    def test_exact_margin_against_the_strongest_wrong_label(self):
        m = labels.margin({"refund": 0.0, "technical": -17.062, "billing": -20.125},
                          gold="refund", floor=-22.242)
        self.assertAlmostEqual(m.value, 17.062)
        self.assertEqual(m.bound, labels.EXACT)

    def test_negative_margin_when_a_wrong_label_leads(self):
        m = labels.margin({"refund": -2.0, "billing": -0.2}, gold="refund", floor=-20.0)
        self.assertAlmostEqual(m.value, -1.8)
        self.assertEqual(m.bound, labels.EXACT)

    def test_no_wrong_label_in_top_list_gives_a_lower_bound(self):
        # Every wrong label is below the 20th token, so the gold label leads by
        # AT LEAST the distance to that 20th token.
        # 中文：錯誤標籤都不在前 20 名，只知道正確答案「至少」領先這麼多。
        m = labels.margin({"refund": 0.0}, gold="refund", floor=-25.0)
        self.assertAlmostEqual(m.value, 25.0)
        self.assertEqual(m.bound, labels.AT_LEAST)

    def test_gold_outside_top_list_gives_an_upper_bound(self):
        m = labels.margin({"billing": -0.1}, gold="refund", floor=-25.0)
        self.assertAlmostEqual(m.value, -24.9)
        self.assertEqual(m.bound, labels.AT_MOST)

    def test_nothing_usable(self):
        self.assertIsNone(labels.margin({}, gold="refund", floor=None))
        self.assertIsNone(labels.margin({}, gold="refund", floor=-5.0))


class LogprobsStatusTest(unittest.TestCase):
    """Per-row check: do the logprobs describe the answer that was returned?"""

    def _lp(self, token):
        return {"token": token, "logprob": -0.0, "top": [[token, -0.0]]}

    def test_matching_first_token(self):
        self.assertEqual(labels.logprobs_status(self._lp("refund"), "refund"), labels.LP_OK)
        self.assertEqual(labels.logprobs_status(self._lp(" Billing"), "Billing."), labels.LP_OK)

    def test_missing(self):
        self.assertEqual(labels.logprobs_status(None, "technical"), labels.LP_MISSING)
        self.assertEqual(labels.logprobs_status({"token": "x", "top": []}, "x"),
                         labels.LP_MISSING)

    def test_first_token_that_is_not_the_start_of_the_answer(self):
        # Seen in the pilot: output 'technical', logprobs starting at '<turn|>'.
        self.assertEqual(labels.logprobs_status(self._lp("<turn|>"), "technical"),
                         labels.LP_MISMATCH)


class PWrongTest(unittest.TestCase):
    """log10 P(the answer is not the gold label), from the gold label's own
    logprob - so it does not need a wrong label to make the top 20."""

    def test_exact_from_the_gold_logprob(self):
        # P(gold) = e^-8.344646857949556e-07 -> P(wrong) = 8.34e-07
        b = labels.p_wrong({"refund": -8.344646857949556e-07}, "refund", -24.0)
        self.assertAlmostEqual(b.value, math.log10(8.344646857949556e-07), places=6)
        self.assertEqual(b.bound, labels.EXACT)

    def test_spelling_variants_count_as_right(self):
        # ' refund' is the gold label too, so its share is not "wrong".
        lps, floor = labels.label_logprobs([["refund", -1e-6], [" refund", -14.0], ["#", -20.0]])
        b = labels.p_wrong(lps, "refund", floor)
        self.assertAlmostEqual(10 ** b.value, 1e-6 - math.exp(-14.0), delta=1e-9)

    def test_gold_rounded_to_certainty_is_a_bound(self):
        # A logprob of exactly 0 (or a sum that rounds above it) only says the
        # wrong share is below what the API can express.
        # 中文：logprob 剛好是 0，只能說「錯的機率低於 API 能表達的最小值」。
        for lp in (0.0, 1e-7):
            b = labels.p_wrong({"refund": lp}, "refund", -24.0)
            self.assertEqual(b.bound, labels.AT_MOST)
            self.assertAlmostEqual(b.value, math.log10(labels.P_WRONG_RESOLUTION))

    def test_gold_outside_the_top_list(self):
        b = labels.p_wrong({"billing": -0.01}, "refund", -20.0)
        self.assertEqual(b.bound, labels.AT_LEAST)
        self.assertAlmostEqual(b.value, math.log10(1 - math.exp(-20.0)))

    def test_nothing_usable(self):
        self.assertIsNone(labels.p_wrong({}, "refund", None))


class ParseStillWorksTest(unittest.TestCase):
    """parse_strict moved here from run.py; run.py must keep exposing it."""

    def test_run_reexports_the_parsers(self):
        import run
        self.assertIs(run.parse_strict, labels.parse_strict)
        self.assertIs(run.parse_lenient, labels.parse_lenient)


if __name__ == "__main__":
    unittest.main()
