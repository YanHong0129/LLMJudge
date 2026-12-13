"""Tests for the regression decision logic.

Deliberately touches neither the DB nor any API: compare_runs is a pure
function taking two runs' data and returning a verdict. This logic is the part
of the project that most needs to be trustworthy, so it has to run in
milliseconds and be perfectly reproducible.

中文：判定邏輯是最該被信任的部分，所以刻意做成純函式，毫秒級且完全可重現。
"""

import unittest

from app.models import Run, RunResult
from app.run_status import RUN_COMPLETED, RUN_FAILED, RUN_RUNNING
from app.regression import (
    aggregate_results,
    effective_deadbands,
    BAND_DEFAULT,
    BAND_MEASURED,
    DEADBAND_EMBEDDING,
    STATUS_INCONCLUSIVE,
    STATUS_PASS,
    STATUS_REGRESSED,
    compare_runs,
)

KEYWORDS = {"tc001": ["Meta", "營收"], "tc002": ["降息", "科技股"]}


def make_run(run_id, version, gen_model="gen-a", judge_model="judge-a",
             temperature=0.7, status=RUN_COMPLETED, judge_prompt_sha="sha-a"):
    return Run(
        id=run_id,
        prompt_name="stock-summary",
        prompt_version=version,
        prompt_template="{input}",
        gen_model=gen_model,
        judge_model=judge_model,
        judge_prompt_sha=judge_prompt_sha,
        gen_temperature=temperature,
        status=status,
    )


def make_result(case_id, keyword=1.0, judge=0.9, embedding=0.90, gen_finish_reason="stop",
                output="whatever", run_id=1):
    return RunResult(
        run_id=run_id,
        test_case_id=case_id,
        output=output,
        gen_finish_reason=gen_finish_reason,
        score_keyword=keyword,
        score_llm_judge=judge,
        score_embedding=embedding,
    )


def compare(baseline_results, candidate_results, baseline_run=None, candidate_run=None,
            deadbands=None, judge_usable=True):
    return compare_runs(
        baseline_run or make_run(1, "v1"),
        candidate_run or make_run(2, "v2"),
        baseline_results,
        candidate_results,
        KEYWORDS,
        deadbands,
        judge_usable=judge_usable,
    )


class TestPerCaseComparison(unittest.TestCase):
    def test_scores_inside_deadband_are_treated_as_no_change(self):
        baseline = [make_result("tc001", judge=0.9, embedding=0.90)]
        candidate = [make_result("tc001", judge=0.85, embedding=0.885)]

        self.assertEqual(compare(baseline, candidate).status, STATUS_PASS)

    def test_judge_drop_beyond_deadband_is_a_regression(self):
        baseline = [make_result("tc001", judge=0.9)]
        candidate = [make_result("tc001", judge=0.6)]

        self.assertEqual(compare(baseline, candidate).status, STATUS_REGRESSED)

    def test_improvement_is_never_a_regression(self):
        baseline = [make_result("tc001", judge=0.5, embedding=0.60)]
        candidate = [make_result("tc001", judge=0.95, embedding=0.95)]

        self.assertEqual(compare(baseline, candidate).status, STATUS_PASS)

    def test_one_collapsed_case_is_not_cancelled_out_by_other_improvements(self):
        """Decision 2: any single regressed case fails the run; improvements elsewhere do not cancel it out.

        中文：任一 case 退步就算退步，不允許被其他 case 的改善抵銷。
        """
        baseline = [
            make_result("tc001", judge=0.9, embedding=0.90),
            make_result("tc002", judge=0.5, embedding=0.60),
        ]
        candidate = [
            make_result("tc001", judge=0.2, embedding=0.30),  # collapsed
            make_result("tc002", judge=1.0, embedding=0.99),  # much improved
        ]

        result = compare(baseline, candidate)
        self.assertEqual(result.status, STATUS_REGRESSED)
        self.assertEqual(
            [c.status for c in result.cases], [STATUS_REGRESSED, STATUS_PASS]
        )


class TestThreeStateHandling(unittest.TestCase):
    def test_judge_returning_none_is_inconclusive_not_pass(self):
        """A case whose judge failed to parse was NOT measured; it is not a pass.

        中文：judge 解析失敗是「沒測到」，不是「測過了沒事」。
        """
        baseline = [make_result("tc001", judge=0.9)]
        candidate = [make_result("tc001", judge=None)]

        result = compare(baseline, candidate)
        self.assertEqual(result.status, STATUS_INCONCLUSIVE)
        self.assertEqual(result.cases[0].status, STATUS_INCONCLUSIVE)

    def test_regressed_case_outranks_inconclusive_case(self):
        """Decision 3: an explicit regression outranks an inconclusive case.

        中文：有明確退步時，退步優先於 inconclusive。
        """
        baseline = [make_result("tc001", judge=0.9), make_result("tc002", judge=0.9)]
        candidate = [make_result("tc001", judge=0.2), make_result("tc002", judge=None)]

        self.assertEqual(compare(baseline, candidate).status, STATUS_REGRESSED)

    def test_case_missing_from_baseline_is_inconclusive(self):
        baseline = [make_result("tc001")]
        candidate = [make_result("tc001"), make_result("tc002")]

        result = compare(baseline, candidate)
        self.assertEqual(result.status, STATUS_INCONCLUSIVE)
        tc002 = next(c for c in result.cases if c.test_case_id == "tc002")
        self.assertEqual(tc002.status, STATUS_INCONCLUSIVE)


class TestJudgeFailedItsCheck(unittest.TestCase):
    """A judge that failed app.judge_check is broken, so its scores are "not
    measured" - the same third state as a judge that returned None."""

    def judge(self, case):
        return next(m for m in case.metrics if m.metric == "llm_judge")

    def test_judge_drop_is_not_called_a_regression(self):
        result = compare(
            [make_result("tc001", judge=0.9)],
            [make_result("tc001", judge=0.2)],
            judge_usable=False,
        )

        judge = self.judge(result.cases[0])
        self.assertEqual(judge.status, STATUS_INCONCLUSIVE)
        self.assertIn("failed its check", judge.note)
        # The numbers stay visible for a human; only the verdict changes.
        # 中文：數字照樣給人看，只是不拿來判定。
        self.assertEqual(judge.delta, -0.7)
        self.assertEqual(result.status, STATUS_INCONCLUSIVE)

    def test_embedding_still_decides_when_the_judge_is_set_aside(self):
        result = compare(
            [make_result("tc001", embedding=0.90)],
            [make_result("tc001", embedding=0.40)],
            judge_usable=False,
        )

        self.assertEqual(result.status, STATUS_REGRESSED)


class TestConfoundingVariables(unittest.TestCase):
    def test_changed_gen_model_makes_the_whole_comparison_inconclusive(self):
        result = compare(
            [make_result("tc001", judge=0.9)],
            [make_result("tc001", judge=0.2)],
            candidate_run=make_run(2, "v2", gen_model="gen-b"),
        )

        self.assertEqual(result.status, STATUS_INCONCLUSIVE)
        self.assertIn("gen_model", result.confounders)

    def test_changed_temperature_makes_the_whole_comparison_inconclusive(self):
        result = compare(
            [make_result("tc001")],
            [make_result("tc001")],
            candidate_run=make_run(2, "v2", temperature=0.0),
        )

        self.assertEqual(result.status, STATUS_INCONCLUSIVE)
        self.assertIn("gen_temperature", result.confounders)

    def test_changed_judge_prompt_makes_the_whole_comparison_inconclusive(self):
        """Same judge model, different judge instructions, is a different ruler.

        Real case: on 2026-11-05 the judge prompt went from "does it cover the
        reference" to "is it faithful to the source and does it cover the
        reference". The same answer can score 0.9 under one and 0.7 under the
        other, with the prompt under test unchanged.
        中文：同一個裁判模型、不同的評分指示，就是另一把尺。
        """
        result = compare(
            [make_result("tc001", judge=0.9)],
            [make_result("tc001", judge=0.7)],
            candidate_run=make_run(2, "v2", judge_prompt_sha="sha-b"),
        )

        self.assertEqual(result.status, STATUS_INCONCLUSIVE)
        self.assertEqual(result.confounders, ("judge_prompt_sha",))


class TestKeywordIsDiagnosticOnly(unittest.TestCase):
    def test_keyword_collapse_alone_does_not_fail_the_run(self):
        """Keyword match is the control group, not a gate: report only.

        中文：keyword 是對照組，不是閘門，只出現在報告裡。
        """
        baseline = [make_result("tc001", keyword=1.0, judge=0.9, embedding=0.90)]
        candidate = [make_result("tc001", keyword=0.0, judge=0.9, embedding=0.90)]

        result = compare(baseline, candidate)
        self.assertEqual(result.status, STATUS_PASS)

        keyword_metric = next(
            m for m in result.cases[0].metrics if m.metric == "keyword"
        )
        self.assertEqual(keyword_metric.status, STATUS_REGRESSED)
        self.assertFalse(keyword_metric.is_gate)

    def test_keyword_deadband_is_one_quantisation_step(self):
        """Two keywords means steps of 0.5; losing one is the smallest measurable
        change, so it counts as noise.

        中文：掉一個關鍵字是最小可測量變化，算雜訊。
        """
        baseline = [make_result("tc001", keyword=1.0)]
        candidate = [make_result("tc001", keyword=0.5)]

        keyword_metric = next(
            m for m in compare(baseline, candidate).cases[0].metrics
            if m.metric == "keyword"
        )
        self.assertEqual(keyword_metric.deadband, 0.5)
        self.assertEqual(keyword_metric.status, STATUS_PASS)


class TestGateMetricRule(unittest.TestCase):
    """Either gate metric dropping fails the case - a deliberate choice.

    judge and embedding measure different things: an answer that stays fluent
    but drops a key fact moves the judge and barely moves embedding similarity.
    Requiring both to agree would make that regression invisible.

    中文：judge 和 embedding 測的是不同東西，要求兩個都退步會漏掉真的退步。
    """

    def test_judge_dropping_alone_fails_the_case(self):
        baseline = [make_result("tc001", judge=0.9, embedding=0.90)]
        candidate = [make_result("tc001", judge=0.4, embedding=0.90)]

        self.assertEqual(compare(baseline, candidate).status, STATUS_REGRESSED)

    def test_embedding_dropping_alone_fails_the_case(self):
        baseline = [make_result("tc001", judge=0.9, embedding=0.90)]
        candidate = [make_result("tc001", judge=0.9, embedding=0.50)]

        self.assertEqual(compare(baseline, candidate).status, STATUS_REGRESSED)


class TestUnfinishedRuns(unittest.TestCase):
    def test_a_failed_run_cannot_be_compared(self):
        """Its scores describe an unknown subset of the cases, not the version.

        中文：失敗的 run 缺了幾個 case 是未知的，分數不能代表那個版本。
        """
        result = compare(
            [make_result("tc001", judge=0.9)],
            [make_result("tc001", judge=0.9)],
            candidate_run=make_run(2, "v2", status=RUN_FAILED),
        )

        self.assertEqual(result.status, STATUS_INCONCLUSIVE)
        self.assertIn("failed", result.note)

    def test_a_still_running_run_cannot_be_compared(self):
        result = compare(
            [make_result("tc001", judge=0.9)],
            [make_result("tc001", judge=0.9)],
            candidate_run=make_run(2, "v2", status=RUN_RUNNING),
        )

        self.assertEqual(result.status, STATUS_INCONCLUSIVE)

    def test_unfinished_outranks_a_confounder(self):
        """Both are inconclusive, but the note must name the real blocker."""
        result = compare(
            [make_result("tc001", judge=0.9)],
            [make_result("tc001", judge=0.9)],
            candidate_run=make_run(2, "v2", gen_model="gen-b", status=RUN_FAILED),
        )

        self.assertEqual(result.status, STATUS_INCONCLUSIVE)
        self.assertIn("unfinished", result.note)


class TestTruncatedGeneration(unittest.TestCase):
    """A cut-off answer scores badly on every metric, which looks exactly like a
    prompt regression. Same argument as a judge returning None: not measured.

    中文：被截斷的答案三個 metric 都很低，跟 prompt 退步長得一樣，所以算沒測到。
    """

    def test_truncated_candidate_is_inconclusive_not_regressed(self):
        baseline = [make_result("tc001", judge=0.9, embedding=0.90)]
        candidate = [make_result("tc001", judge=0.1, embedding=0.20,
                                 gen_finish_reason="length")]

        result = compare(baseline, candidate)

        self.assertEqual(result.status, STATUS_INCONCLUSIVE)
        self.assertEqual(result.cases[0].status, STATUS_INCONCLUSIVE)
        self.assertIn("did not finish normally", result.cases[0].note)

    def test_truncated_baseline_is_also_inconclusive(self):
        """A truncated baseline makes the candidate look artificially good."""
        baseline = [make_result("tc001", judge=0.1, embedding=0.20,
                                gen_finish_reason="length")]
        candidate = [make_result("tc001", judge=0.9, embedding=0.90)]

        self.assertEqual(compare(baseline, candidate).status, STATUS_INCONCLUSIVE)

    def test_metrics_are_still_reported_for_a_truncated_case(self):
        """The numbers stay visible for diagnosis; only the verdict is withheld."""
        baseline = [make_result("tc001", judge=0.9)]
        candidate = [make_result("tc001", judge=0.1, gen_finish_reason="length")]

        metrics = compare(baseline, candidate).cases[0].metrics

        self.assertEqual(len(metrics), 3)
        judge_metric = next(m for m in metrics if m.metric == "llm_judge")
        self.assertAlmostEqual(judge_metric.delta, -0.8)

    def test_a_normal_finish_reason_is_unaffected(self):
        baseline = [make_result("tc001", judge=0.9, gen_finish_reason="stop")]
        candidate = [make_result("tc001", judge=0.88, gen_finish_reason="stop")]

        self.assertEqual(compare(baseline, candidate).status, STATUS_PASS)


class TestAbnormalFinishReasons(unittest.TestCase):
    """Any finish_reason other than "stop" means the answer is not trustworthy.

    The first version of this check hard-coded "length". A provider returned
    "error" instead, the broken generation was scored as valid, and it landed in
    a noise-floor measurement where it inflated the suggested threshold 13x.

    中文：原本只認得 "length"，provider 回 "error" 就漏掉了，壞資料被當成正常樣本。
    """

    def test_finish_reason_error_is_inconclusive(self):
        """This is the exact value seen in production (run 628)."""
        baseline = [make_result("tc001", judge=0.9)]
        candidate = [make_result("tc001", judge=0.3, gen_finish_reason="error")]

        result = compare(baseline, candidate)

        self.assertEqual(result.status, STATUS_INCONCLUSIVE)
        self.assertIn("error", result.cases[0].note)

    def test_an_unknown_future_finish_reason_is_also_inconclusive(self):
        """The rule enumerates success, not failure, so new values are covered."""
        baseline = [make_result("tc001", judge=0.9)]
        candidate = [make_result("tc001", judge=0.3, gen_finish_reason="content_filter")]

        self.assertEqual(compare(baseline, candidate).status, STATUS_INCONCLUSIVE)

    def test_a_missing_finish_reason_is_not_treated_as_broken(self):
        """Rows written before the column existed cannot be judged broken."""
        baseline = [make_result("tc001", judge=0.9, gen_finish_reason=None)]
        candidate = [make_result("tc001", judge=0.88, gen_finish_reason=None)]

        self.assertEqual(compare(baseline, candidate).status, STATUS_PASS)


class TestMeasuredDeadbands(unittest.TestCase):
    """A case with a measured noise floor uses its own number, not the default.

    Measurement showed noise is per case: tc001's embedding moved 0.121 across
    identical runs while tc002's moved 0.058. One global number is either deaf
    for the quiet case or twitchy for the noisy one.

    中文：雜訊是每個 case 自己的性質，一個全域數字不可能同時適合兩邊。
    """

    def test_a_measured_band_can_be_wider_than_the_default(self):
        """A noisy case should stop crying wolf once its noise is known."""
        baseline = [make_result("tc001", embedding=0.90)]
        candidate = [make_result("tc001", embedding=0.70)]  # delta -0.20

        on_default = compare(baseline, candidate)
        on_measured = compare(baseline, candidate, deadbands={"tc001": {"embedding": 0.30}})

        self.assertEqual(on_default.status, STATUS_REGRESSED)
        self.assertEqual(on_measured.status, STATUS_PASS)

    def test_a_measured_band_can_be_stricter_than_the_default(self):
        """The real case: tc002 is quiet (measured 0.069), so measuring it makes
        the tool MORE sensitive than the conservative 0.15 fallback.

        中文：量過之後反而更敏感——保底值是故意設寬的。
        """
        baseline = [make_result("tc002", embedding=0.90)]
        candidate = [make_result("tc002", embedding=0.81)]

        loose = compare(baseline, candidate)
        measured = compare(baseline, candidate, deadbands={"tc002": {"embedding": 0.069}})

        self.assertEqual(loose.status, STATUS_PASS)
        self.assertEqual(measured.status, STATUS_REGRESSED)

    def test_the_report_says_whether_a_band_was_measured_or_guessed(self):
        """Otherwise you cannot tell a real threshold from a placeholder."""
        result = compare(
            [make_result("tc001")], [make_result("tc001")],
            deadbands={"tc001": {"embedding": 0.145}},
        )
        metrics = {m.metric: m for m in result.cases[0].metrics}

        self.assertEqual(metrics["embedding"].band_source, BAND_MEASURED)
        self.assertEqual(metrics["llm_judge"].band_source, BAND_DEFAULT)

    def test_an_unmeasured_case_falls_back_to_the_default(self):
        result = compare(
            [make_result("tc001")], [make_result("tc001")],
            deadbands={"tc002": {"embedding": 0.069}},
        )
        embedding = next(m for m in result.cases[0].metrics if m.metric == "embedding")

        self.assertEqual(embedding.deadband, DEADBAND_EMBEDDING)
        self.assertEqual(embedding.band_source, BAND_DEFAULT)


class TestAggregateResults(unittest.TestCase):
    """Several runs of one version collapse into a single median point."""

    def test_median_ignores_an_outlier(self):
        rows = [make_result("tc001", judge=j) for j in (0.90, 0.95, 0.30)]

        aggregated = aggregate_results(rows)

        self.assertEqual(aggregated.score_llm_judge, 0.90)
        self.assertEqual(aggregated.n_runs, 3)

    def test_runs_whose_generation_broke_are_not_pooled(self):
        """The real case: run 628 returned finish_reason='error' and scored 0.30."""
        rows = [
            make_result("tc001", judge=0.90),
            make_result("tc001", judge=0.30, gen_finish_reason="error"),
            make_result("tc001", judge=0.95),
        ]

        aggregated = aggregate_results(rows)

        self.assertEqual(aggregated.n_runs, 2)
        self.assertAlmostEqual(aggregated.score_llm_judge, 0.925)

    def test_a_missing_judge_score_does_not_drag_the_median_down(self):
        rows = [make_result("tc001", judge=j) for j in (0.90, None, 0.95)]

        self.assertAlmostEqual(aggregate_results(rows).score_llm_judge, 0.925)

    def test_all_runs_broken_yields_nothing_to_compare(self):
        rows = [make_result("tc001", gen_finish_reason="error")]

        self.assertIsNone(aggregate_results(rows))

    def test_pooling_makes_the_verdict_independent_of_run_order(self):
        """The flaw this replaced: tc001's v1 judge scores were 0.90/0.95/0.90/0.95
        and whichever ran last became the baseline.

        中文：原本是「哪一次最後跑完」決定 baseline。
        """
        scores = (0.90, 0.95, 0.90, 0.95)
        one_order = aggregate_results([make_result("tc001", judge=j) for j in scores])
        other_order = aggregate_results(
            [make_result("tc001", judge=j) for j in reversed(scores)]
        )

        self.assertEqual(one_order.score_llm_judge, other_order.score_llm_judge)


class TestEffectiveDeadbands(unittest.TestCase):
    """The threshold is the wider of the two versions' measured noise.

    Measured: tc001's judge spread was 0.05 under v1 and 0.15 under v2. Using
    only v1's number flags a difference that v2 produces on its own from run to run.

    中文：只要有一邊本來就會抖那麼多，那個差距就不能歸因給版本改動。
    """

    def test_the_wider_measurement_wins(self):
        combined = effective_deadbands(
            {"tc001": {"llm_judge": 0.06}},
            {"tc001": {"llm_judge": 0.18}},
        )

        self.assertEqual(combined["tc001"]["llm_judge"], 0.18)

    def test_it_does_not_matter_which_side_is_noisier(self):
        combined = effective_deadbands(
            {"tc001": {"embedding": 0.145}},
            {"tc001": {"embedding": 0.026}},
        )

        self.assertEqual(combined["tc001"]["embedding"], 0.145)

    def test_a_metric_measured_on_only_one_side_is_still_used(self):
        combined = effective_deadbands(
            {"tc001": {"llm_judge": 0.06}},
            {"tc001": {"embedding": 0.03}},
        )

        self.assertEqual(combined["tc001"], {"llm_judge": 0.06, "embedding": 0.03})

    def test_cases_from_both_sides_are_merged(self):
        combined = effective_deadbands(
            {"tc001": {"llm_judge": 0.06}},
            {"tc002": {"llm_judge": 0.12}},
        )

        self.assertEqual(sorted(combined), ["tc001", "tc002"])

    def test_no_measurements_yields_nothing_so_defaults_apply(self):
        self.assertEqual(effective_deadbands({}, {}), {})

    def test_the_wider_band_can_flip_a_verdict_to_pass(self):
        """The real tc001 case: -0.075 is a regression against v1's 0.06 band,
        and noise against v2's 0.18 band."""
        baseline = [make_result("tc001", judge=0.925)]
        candidate = [make_result("tc001", judge=0.850)]

        v1_only = compare(baseline, candidate, deadbands={"tc001": {"llm_judge": 0.06}})
        combined = compare(baseline, candidate, deadbands=effective_deadbands(
            {"tc001": {"llm_judge": 0.06}}, {"tc001": {"llm_judge": 0.18}},
        ))

        self.assertEqual(v1_only.status, STATUS_REGRESSED)
        self.assertEqual(combined.status, STATUS_PASS)


class TestRepresentativeOutput(unittest.TestCase):
    """Scores can be averaged; sentences cannot.

    中文：分數可以取中位數，句子不行，所以要挑一次有代表性的。
    """

    def test_it_picks_the_run_closest_to_the_median(self):
        rows = [
            make_result("tc001", embedding=0.70, output="the unlucky one", run_id=1),
            make_result("tc001", embedding=0.85, output="the typical one", run_id=2),
            make_result("tc001", embedding=0.99, output="the lucky one", run_id=3),
        ]

        aggregated = aggregate_results(rows)

        self.assertEqual(aggregated.output, "the typical one")
        self.assertEqual(aggregated.source_run_id, 2)

    def test_a_broken_run_can_never_be_the_representative(self):
        """Its text is a fragment; showing it would misrepresent the version."""
        rows = [
            make_result("tc001", embedding=0.85, output="a full answer", run_id=1),
            make_result("tc001", embedding=0.10, output="half a sen",
                        gen_finish_reason="error", run_id=2),
        ]

        self.assertEqual(aggregate_results(rows).output, "a full answer")

    def test_the_sample_count_travels_with_the_text(self):
        """The UI has to be able to say 'one run of three'."""
        rows = [make_result("tc001", embedding=0.9, run_id=i) for i in range(1, 4)]

        self.assertEqual(aggregate_results(rows).n_runs, 3)


if __name__ == "__main__":
    unittest.main()
