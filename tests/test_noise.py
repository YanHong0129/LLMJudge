"""Tests for the noise-floor measurement (approach C).

Pure: no DB, no API. Same reasoning as test_regression.py - the number this
produces will replace a guessed threshold, so it has to be trustworthy.

中文：這裡算出來的數字會拿去取代猜出來的門檻，所以必須可信。
"""

import unittest

from app.models import RunResult
from app.noise import (
    METRIC_FLOORS,
    MIN_SAMPLES_FOR_SUGGESTION,
    NOISE_MARGIN,
    deadband_records,
    noise_report,
)

KEYWORDS = {"tc001": ["Meta", "營收"]}


def rows(judges=(), embeddings=(), keywords=None, finishes=None):
    n = max(len(judges), len(embeddings))
    keywords = keywords if keywords is not None else [1.0] * n
    finishes = finishes if finishes is not None else ["stop"] * n
    return [
        RunResult(
            run_id=i, test_case_id="tc001", output="x",
            gen_finish_reason=finishes[i],
            score_keyword=keywords[i],
            score_llm_judge=judges[i] if i < len(judges) else 0.9,
            score_embedding=embeddings[i] if i < len(embeddings) else 0.9,
        )
        for i in range(n)
    ]


def report_for(**kwargs):
    return noise_report("stock-summary", "v1", {"tc001": rows(**kwargs)}, KEYWORDS)


def metric(report, name):
    return next(m for m in report.cases[0].metrics if m.metric == name)


class TestSpread(unittest.TestCase):
    def test_spread_is_the_largest_gap_between_any_two_runs(self):
        judge = metric(report_for(judges=(0.85, 1.00, 0.90)), "llm_judge")

        self.assertEqual(judge.observed_min, 0.85)
        self.assertEqual(judge.observed_max, 1.00)
        self.assertAlmostEqual(judge.largest_drop, 0.15)

    def test_suggested_deadband_adds_the_margin(self):
        judge = metric(report_for(judges=(0.85, 1.00, 0.90)), "llm_judge")

        self.assertAlmostEqual(judge.suggested_deadband, round(0.15 * NOISE_MARGIN, 4))

    def test_identical_scores_give_a_zero_spread(self):
        judge = metric(report_for(judges=(0.9, 0.9, 0.9)), "llm_judge")

        self.assertEqual(judge.largest_drop, 0.0)

    def test_a_zero_spread_is_floored_at_one_judge_step(self):
        """Five identical samples say the case is stable; they do not prove the
        judge can never move one rubric notch.

        中文：量到 0 不代表永遠不會動，門檻不能低於 judge 表達得出來的最小變化。
        """
        judge = metric(report_for(judges=(1.0, 1.0, 1.0, 1.0, 1.0)), "llm_judge")

        self.assertEqual(judge.largest_drop, 0.0)
        self.assertEqual(judge.suggested_deadband, METRIC_FLOORS["llm_judge"])

    def test_embedding_has_no_floor_because_it_is_continuous(self):
        """The floor exists for a discrete scale; embedding does not have one."""
        embedding = metric(
            report_for(judges=(0.9, 0.9, 0.9), embeddings=(0.9, 0.9, 0.9)), "embedding"
        )

        self.assertEqual(embedding.suggested_deadband, 0.0)


class TestMissingSamples(unittest.TestCase):
    def test_a_none_judge_score_is_missing_not_zero(self):
        """Counting None as 0.0 would invent an enormous fake spread and make
        the deadband so wide that nothing is ever a regression.

        中文：把 None 當 0 會造出一個假的巨大散布，門檻寬到永遠測不出退步。
        """
        judge = metric(report_for(judges=(0.9, None, 0.85)), "llm_judge")

        self.assertEqual(judge.n_missing, 1)
        self.assertEqual(judge.n_usable, 2)
        self.assertEqual(judge.observed_min, 0.85)
        self.assertAlmostEqual(judge.largest_drop, 0.05)

    def test_too_few_usable_samples_reports_spread_but_suggests_nothing(self):
        judge = metric(report_for(judges=(0.9, 0.8)), "llm_judge")

        self.assertEqual(judge.n_usable, 2)
        self.assertAlmostEqual(judge.largest_drop, 0.1)
        self.assertIsNone(judge.suggested_deadband)
        self.assertIn("not", judge.note)

    def test_a_single_sample_yields_no_numbers_at_all(self):
        judge = metric(report_for(judges=(0.9,)), "llm_judge")

        self.assertIsNone(judge.largest_drop)
        self.assertIsNone(judge.observed_min)
        self.assertIsNone(judge.suggested_deadband)

    def test_minimum_for_a_suggestion_is_more_than_two(self):
        """Two points give you a difference, not a spread."""
        self.assertGreater(MIN_SAMPLES_FOR_SUGGESTION, 2)


class TestKeywordIsNotDrivenByNoise(unittest.TestCase):
    def test_keyword_is_reported_but_marked_diagnostic(self):
        kw = metric(report_for(judges=(0.9, 0.9, 0.9), keywords=[1.0, 0.5, 1.0]), "keyword")

        self.assertFalse(kw.is_gate)
        self.assertIn("quantisation", kw.note)

    def test_gate_metrics_are_marked_as_gates(self):
        report = report_for(judges=(0.9, 0.85, 0.9))

        self.assertTrue(metric(report, "llm_judge").is_gate)
        self.assertTrue(metric(report, "embedding").is_gate)


class TestReportHonesty(unittest.TestCase):
    def test_the_note_refuses_to_imply_statistical_significance(self):
        report = report_for(judges=(0.9, 0.85, 1.0))

        self.assertIn("p-value", report.note)
        self.assertEqual(report.n_runs, 3)


class TestBrokenRunsAreNotNoise(unittest.TestCase):
    """A failed generation is not a sample of normal behaviour.

    This is the real bug that produced it: run 628 returned
    gen_finish_reason="error", the answer was a fragment, the judge scored it
    0.30, and the measured judge spread jumped from 0.05 to 0.65 - suggesting a
    threshold of 0.78, which would have made every regression undetectable.

    中文：一次壞掉的 generation 讓量到的散布從 0.05 變成 0.65，
    建議門檻 0.78 會讓整個工具永遠測不出退步。
    """

    def test_a_failed_generation_is_excluded_from_the_spread(self):
        report = noise_report(
            "stock-summary", "v1",
            {"tc001": rows(judges=(0.90, 0.95, 0.30, 0.90, 0.95),
                           finishes=["stop", "stop", "error", "stop", "stop"])},
            KEYWORDS,
        )
        judge = metric(report, "llm_judge")

        self.assertEqual(report.cases[0].n_excluded, 1)
        self.assertEqual(judge.n_usable, 4)
        self.assertAlmostEqual(judge.largest_drop, 0.05)

    def test_without_the_exclusion_the_threshold_would_be_absurd(self):
        """Guards the size of the mistake, not just its presence."""
        contaminated = noise_report(
            "stock-summary", "v1",
            {"tc001": rows(judges=(0.90, 0.95, 0.30, 0.90, 0.95),
                           finishes=["stop"] * 5)},
            KEYWORDS,
        )

        self.assertGreater(metric(contaminated, "llm_judge").suggested_deadband, 0.7)

    def test_the_exclusion_is_reported_not_silent(self):
        report = noise_report(
            "stock-summary", "v1",
            {"tc001": rows(judges=(0.9, 0.9, 0.9), finishes=["stop", "error", "stop"])},
            KEYWORDS,
        )

        self.assertIn("did not finish normally", report.cases[0].note)


class TestDeadbandRecords(unittest.TestCase):
    def test_only_gate_metrics_are_stored(self):
        """keyword's threshold comes from its value range, not from noise.

        中文：keyword 的門檻來自離散值域，量雜訊會量出 0.0，反而變得過度敏感。
        """
        records = deadband_records(report_for(judges=(0.9, 0.85, 0.95)))

        self.assertEqual({r.metric for r in records}, {"llm_judge", "embedding"})

    def test_nothing_is_stored_without_enough_samples(self):
        self.assertEqual(deadband_records(report_for(judges=(0.9, 0.85))), ())

    def test_records_carry_the_evidence_behind_the_number(self):
        record = next(
            r for r in deadband_records(report_for(judges=(0.85, 1.00, 0.90)))
            if r.metric == "llm_judge"
        )

        self.assertAlmostEqual(record.observed_spread, 0.15)
        self.assertEqual(record.n_samples, 3)
        self.assertAlmostEqual(record.deadband, round(0.15 * NOISE_MARGIN, 4))


if __name__ == "__main__":
    unittest.main()
