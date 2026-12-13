"""Regression detection between two prompt versions.

Pure functions: no DB, no API calls. Input is the data of two runs, output is
the answer to "did v2 get worse than v1?".

Four premises, all deliberate design choices rather than shortcuts:

1. **Compare case by case; never average the run.**
   Averaging gets diluted by N: one case collapsing from 0.85 to 0.61 moves a
   3-case average by 0.08, and a 10-case average by 0.024. The more test cases
   you add, the blinder the alarm gets — exactly backwards.
   中文：平均會被 N 稀釋，case 加越多告警越瞎，方向完全相反。

2. **Each metric gets its own deadband.**
   The three scorers have different value-range properties, so a single shared
   threshold is guaranteed to be wrong for at least one of them.
   中文：三個 scorer 值域性質不同，共用一個門檻必然有一個是錯的。

3. **Three states, not two.**
   "Not measured" must stay distinct from "measured and fine". The judge returns
   None when its JSON fails to parse; treating that as 0 manufactures fake
   regressions, and skipping it disguises itself as a pass.
   中文：inconclusive ≠ pass。judge 回 None 是「沒測到」，不是「沒事」。

4. **Keyword match is diagnostic only, never a gate.**
   Its role in this project is the control group — it exists to show that the
   other two scorers catch what a dumb method cannot. Using a control group as a
   release gate is a misuse of it.
   中文：keyword 是對照組，拿對照組當閘門是誤用，只放進報告當診斷資訊。
"""

from dataclasses import dataclass, replace
from statistics import median
from typing import Dict, Optional, Sequence, Tuple

from app.run_status import RUN_COMPLETED

STATUS_PASS = "pass"
STATUS_REGRESSED = "regressed"
STATUS_INCONCLUSIVE = "inconclusive"

# Precedence for rolling three states up. An explicit regression outranks
# everything; if nothing regressed but something was not measured, the result is
# "not measured". "Not measured" is never quietly promoted to a pass — that is
# the only reason the third state exists.
# 中文：優先序 regressed > inconclusive > pass。inconclusive 永遠不會被偷偷
# 升級成 pass，這是三態存在的唯一理由。
_PRECEDENCE = (STATUS_REGRESSED, STATUS_INCONCLUSIVE, STATUS_PASS)

# WARNING: the two constants below are PLACEHOLDERS, not measured values.
# Once approach C is done (re-run the same prompt version k times unchanged and
# observe the spread), replace them with the measured noise floor. The decision
# logic does not change — only these constants do.
# 中文：這兩個是猜的，不是量出來的。做法 C 量完雜訊底線再換掉，判定邏輯不用改。
#
# These are now FALLBACKS, used only for a case that has never been measured.
# A case with a measured noise floor uses its own value (see MetricDeadband).
#
# They are set to the widest spread measured so far, deliberately: a case nobody
# has measured should err towards missing a small regression rather than
# inventing one. Measured values are narrower and therefore more sensitive.
#
# The original guesses were 0.10 and 0.03, and measurement showed the ordering
# was backwards: the judge is the steady instrument (spread 0.00-0.05) and
# embedding is the restless one (0.058-0.121).
# 中文：這兩個現在只是「沒量過的 case」的保底值。原本猜的大小關係是反的——
# judge 其實很穩，embedding 才是飄的那個。
DEADBAND_LLM_JUDGE = 0.10
DEADBAND_EMBEDDING = 0.15

BAND_MEASURED = "measured"
BAND_DEFAULT = "default"

METRIC_KEYWORD = "keyword"
METRIC_LLM_JUDGE = "llm_judge"
METRIC_EMBEDDING = "embedding"

# If any of these changed, a score difference can no longer be attributed to the
# prompt. Free model IDs rotate regularly, so this check is not defensive
# paranoia — it will actually fire.
#
# judge_prompt_sha joined on 2026-12-10. The judge prompt changed on 2026-11-05
# with the judge model unchanged, and nothing here noticed: a baseline scored
# under the old instructions could be compared against a candidate scored under
# the new ones, and noise bands measured under the old ones were reused. The diff
# route and the worker build their queries from this tuple (config_of here,
# same_config in app.models). Adding a field still needs a column on Run and
# MetricDeadband, and a line in scripts/measure_noise.py, which filters on
# today's constants and lists them by hand.
# 中文：免費模型 ID 會常態性輪替，這個檢查是會真的觸發的，不是防呆。
# 裁判 prompt 在 11/05 改過、模型沒換，當時這裡完全沒發現。
CONFOUNDING_FIELDS = ("gen_model", "judge_model", "judge_prompt_sha", "gen_temperature")


def config_of(run) -> Tuple:
    """The settings besides the prompt that a run's scores depend on."""
    return tuple(getattr(run, field) for field in CONFOUNDING_FIELDS)

# A generation that did not finish normally was cut off mid-answer. Every metric
# then scores a fragment: keyword misses terms the full answer would have
# contained, embedding compares a fragment to a complete reference, and the judge
# marks it incomplete. The result is indistinguishable from a prompt that got
# much worse - so it is "not measured", exactly like a judge returning None.
#
# This checks for "not a normal stop" rather than a list of bad values. The
# first version hard-coded "length" and a provider returned "error" instead, so
# a broken generation was scored as if it were valid - it landed in a noise-floor
# measurement and inflated the suggested threshold by 13x. Enumerating failures
# means missing the one you did not think of; enumerating success does not.
# 中文：原本寫死 "length"，結果 provider 回 "error"，壞掉的 generation 就被當成
# 正常分數算進去了。列舉「失敗有哪些」一定會漏，列舉「成功長什麼樣」才不會。
NORMAL_FINISH = "stop"


def finished_normally(result) -> bool:
    """None means the row predates the column, so it cannot be judged broken."""
    reason = getattr(result, "gen_finish_reason", None)
    return reason is None or reason == NORMAL_FINISH


@dataclass(frozen=True)
class MetricComparison:
    metric: str
    baseline: Optional[float]
    candidate: Optional[float]
    delta: Optional[float]
    deadband: Optional[float]
    status: str
    is_gate: bool
    band_source: str = BAND_DEFAULT
    note: str = ""


@dataclass(frozen=True)
class CaseComparison:
    test_case_id: str
    status: str
    metrics: Tuple[MetricComparison, ...]
    note: str = ""


@dataclass(frozen=True)
class RunComparison:
    baseline_run_id: Optional[int]
    candidate_run_id: Optional[int]
    baseline_version: str
    candidate_version: str
    status: str
    confounders: Tuple[str, ...]
    cases: Tuple[CaseComparison, ...]
    note: str = ""


def keyword_deadband(expected_keywords: Sequence[str]) -> Optional[float]:
    """Keyword score is k/len(keywords) — a discrete value.

    Two keywords means the score can only move in steps of 0.5; three keywords,
    0.33. Setting a 0.05 threshold on such a range is meaningless, because a
    change that small physically cannot occur. The deadband can only be one
    quantisation step, which reads as: losing one keyword is noise, losing two
    is signal.

    中文：keyword 分數是離散的，2 個關鍵字就是 0.5 一跳。deadband 只能是一個
    量化步長 —— 掉一個關鍵字算雜訊，掉兩個才算訊號。
    """
    if not expected_keywords:
        return None
    return 1 / len(expected_keywords)


@dataclass(frozen=True)
class AggregatedResult:
    """One version's scores for one case, summarised across its runs.

    Comparing single runs made the verdict depend on which run finished last:
    tc001's five identical v1 runs scored 0.90, 0.95, 0.90, 0.95 on the judge, and
    whichever landed last became the baseline. That moved the delta between
    -0.05 and -0.10, either side of the measured 0.06 band.

    The median rather than the mean, because one bad run should move the answer
    as little as possible - and a bad run is not hypothetical here, one
    generation came back as a broken fragment.

    中文：用單一次 run 當 baseline，等於讓「哪一次最後跑完」決定判定結果。
    取中位數是為了讓少數離群值影響最小。
    """

    test_case_id: str
    score_keyword: Optional[float]
    score_llm_judge: Optional[float]
    score_embedding: Optional[float]
    gen_finish_reason: str
    n_runs: int
    # The scores are a median across runs, but text cannot be averaged. This is
    # the answer from the single run whose score sits closest to that median, so
    # the words on screen belong to a typical run rather than a lucky or unlucky
    # one. It is one sample of n_runs, and the UI has to say so.
    # 中文：分數是中位數，但文字沒辦法取中位數。這裡挑分數最接近中位數的那一次，
    # 而且必須在畫面上標明它只是 n 次裡的 1 次。
    output: str = ""
    source_run_id: Optional[int] = None


def aggregate_results(rows: Sequence) -> Optional[AggregatedResult]:
    """Median across runs, ignoring any whose generation did not finish normally."""
    usable = [r for r in rows if finished_normally(r)]
    if not usable:
        return None

    def med(values):
        present = [v for v in values if v is not None]
        return round(median(present), 6) if present else None

    median_embedding = med([r.score_embedding for r in usable])
    representative = usable[0]
    if median_embedding is not None:
        representative = min(
            (r for r in usable if r.score_embedding is not None),
            key=lambda r: abs(r.score_embedding - median_embedding),
            default=usable[0],
        )

    return AggregatedResult(
        usable[0].test_case_id,
        med([r.score_keyword for r in usable]),
        med([r.score_llm_judge for r in usable]),
        med([r.score_embedding for r in usable]),
        NORMAL_FINISH,
        len(usable),
        representative.output,
        representative.run_id,
    )


def _rollup(statuses: Sequence[str]) -> str:
    for status in _PRECEDENCE:
        if status in statuses:
            return status
    return STATUS_INCONCLUSIVE


def _compare_metric(
    metric: str,
    baseline: Optional[float],
    candidate: Optional[float],
    deadband: Optional[float],
    is_gate: bool,
    band_source: str = BAND_DEFAULT,
) -> MetricComparison:
    if baseline is None or candidate is None:
        # A None from the judge means the case was not measured. Do not
        # substitute 0, and do not skip it.
        # 中文：judge 回 None 就是沒測到。這裡不補 0、不跳過。
        missing = "baseline" if baseline is None else "candidate"
        return MetricComparison(
            metric, baseline, candidate, None, deadband, STATUS_INCONCLUSIVE,
            is_gate, band_source,
            note=f"no score on the {missing} side (judge failed to parse, or not scored)",
        )
    if deadband is None:
        return MetricComparison(
            metric, baseline, candidate, None, deadband, STATUS_INCONCLUSIVE,
            is_gate, band_source,
            note="deadband is undefined (test case has no expected_keywords)",
        )

    delta = round(candidate - baseline, 6)
    # Only a drop larger than the deadband counts as a regression. Improvements
    # and flat results are both a pass — this is a regression test, not a
    # leaderboard.
    # 中文：這是回歸測試，不是最佳化排行榜。改善和持平都算 pass。
    status = STATUS_REGRESSED if delta < -deadband else STATUS_PASS
    return MetricComparison(
        metric, baseline, candidate, delta, deadband, status, is_gate, band_source
    )


def effective_deadbands(
    baseline_bands: Dict[str, Dict[str, float]],
    candidate_bands: Dict[str, Dict[str, float]],
) -> Dict[str, Dict[str, float]]:
    """Per case and metric, take the wider of the two versions' measured noise.

    If either version wobbles that much on its own, a difference of that size
    cannot be attributed to the change: you would be unable to tell a real drop
    from the noisier side simply being noisy.

    Concretely: tc001's judge spread was 0.05 under v1 and 0.15 under v2. Using
    only v1's number would flag a 0.075 difference that v2 produces from run to
    run anyway.

    中文：只要其中一邊本來就會抖那麼多，這個差距就無法歸因給版本改動。
    """
    combined: Dict[str, Dict[str, float]] = {}
    for source in (baseline_bands, candidate_bands):
        for case_id, metrics in source.items():
            for metric, band in metrics.items():
                existing = combined.setdefault(case_id, {}).get(metric)
                combined[case_id][metric] = band if existing is None else max(existing, band)
    return combined


def _band(bands: Dict[str, float], metric: str, fallback: float):
    """A case's own measured noise floor, or the conservative fallback."""
    measured = bands.get(metric)
    if measured is None:
        return fallback, BAND_DEFAULT
    return measured, BAND_MEASURED


def _set_aside(comparison: MetricComparison, reason: str) -> MetricComparison:
    """Keep the numbers for a human to read, but do not let them decide."""
    return replace(comparison, status=STATUS_INCONCLUSIVE, note=reason)


def _compare_case(
    test_case_id: str,
    baseline_result,
    candidate_result,
    expected_keywords: Sequence[str],
    bands: Optional[Dict[str, float]] = None,
    judge_usable: bool = True,
) -> CaseComparison:
    if baseline_result is None or candidate_result is None:
        missing = "baseline" if baseline_result is None else "candidate"
        return CaseComparison(
            test_case_id, STATUS_INCONCLUSIVE, (),
            note=f"test case is absent from the {missing} run; nothing to compare against",
        )

    incomplete = tuple(
        f"{label} (gen_finish_reason={getattr(result, 'gen_finish_reason', None)!r})"
        for label, result in (("baseline", baseline_result), ("candidate", candidate_result))
        if not finished_normally(result)
    )

    bands = bands or {}
    judge_band, judge_src = _band(bands, METRIC_LLM_JUDGE, DEADBAND_LLM_JUDGE)
    embed_band, embed_src = _band(bands, METRIC_EMBEDDING, DEADBAND_EMBEDDING)

    judge = _compare_metric(
        METRIC_LLM_JUDGE,
        baseline_result.score_llm_judge,
        candidate_result.score_llm_judge,
        judge_band,
        is_gate=True,
        band_source=judge_src,
    )
    if not judge_usable:
        # A judge that failed app.judge_check is broken, so its scores are "not
        # measured" - the same state as a judge that returned None.
        # 中文：沒通過檢查的裁判是壞的，它的分數等於沒測到。
        judge = _set_aside(
            judge, "the judge failed its check (see /runs/diff judge_check); "
                   "its scores are shown but do not decide the verdict",
        )

    metrics = (
        _compare_metric(
            METRIC_KEYWORD,
            baseline_result.score_keyword,
            candidate_result.score_keyword,
            keyword_deadband(expected_keywords),
            is_gate=False,
        ),
        judge,
        _compare_metric(
            METRIC_EMBEDDING,
            baseline_result.score_embedding,
            candidate_result.score_embedding,
            embed_band,
            is_gate=True,
            band_source=embed_src,
        ),
    )

    # Only gate metrics decide the verdict; the keyword status stays in the
    # report as diagnostic information.
    # 中文：只有 gate metric 參與判定，keyword 的狀態只留在報告裡當診斷。
    gate_statuses = [m.status for m in metrics if m.is_gate]
    if incomplete:
        # Metrics are still computed so a human can see the numbers, but the
        # verdict cannot be a score: these numbers describe a cut-off answer.
        # 中文：數字照算給人看，但判定不能當成分數，這些數字描述的是半截答案。
        return CaseComparison(
            test_case_id, STATUS_INCONCLUSIVE, metrics,
            note=(
                "generation did not finish normally: "
                + " and ".join(incomplete)
                + "; the scores below describe an incomplete answer, not the prompt"
            ),
        )
    return CaseComparison(test_case_id, _rollup(gate_statuses), metrics)


def _confounders(baseline_run, candidate_run) -> Tuple[str, ...]:
    return tuple(
        field
        for field in CONFOUNDING_FIELDS
        if getattr(baseline_run, field) != getattr(candidate_run, field)
    )


def compare_runs(
    baseline_run,
    candidate_run,
    baseline_results: Sequence,
    candidate_results: Sequence,
    keywords_by_case: Dict[str, Sequence[str]],
    deadbands_by_case: Optional[Dict[str, Dict[str, float]]] = None,
    judge_usable: bool = True,
) -> RunComparison:
    baseline_by_case = {r.test_case_id: r for r in baseline_results}
    candidate_by_case = {r.test_case_id: r for r in candidate_results}

    cases = tuple(
        _compare_case(
            case_id,
            baseline_by_case.get(case_id),
            candidate_by_case.get(case_id),
            keywords_by_case.get(case_id, ()),
            (deadbands_by_case or {}).get(case_id),
            judge_usable,
        )
        for case_id in sorted(baseline_by_case.keys() | candidate_by_case.keys())
    )

    # A run that never finished has an unknown number of missing cases, so its
    # scores are not a description of that version. Check this before anything
    # else - it outranks every other reason a comparison might fail.
    # 中文：沒跑完的 run 缺了幾個 case 是未知的，它的分數不能代表那個版本。
    unfinished = tuple(
        f"{label} run status is '{run.status}'"
        for label, run in (("baseline", baseline_run), ("candidate", candidate_run))
        if run.status != RUN_COMPLETED
    )
    if unfinished:
        return RunComparison(
            baseline_run.id, candidate_run.id,
            baseline_run.prompt_version, candidate_run.prompt_version,
            STATUS_INCONCLUSIVE, (), cases,
            note="cannot compare an unfinished run: " + "; ".join(unfinished),
        )

    confounders = _confounders(baseline_run, candidate_run)
    if confounders:
        # The per-case numbers are still computed so a human can look at them,
        # but the overall verdict has to be inconclusive: something other than
        # the prompt moved, so the score change cannot be attributed to it.
        # 中文：prompt 以外的東西也動了，分數變化無法歸因給 prompt，
        # 逐 case 數字只能當診斷看。
        note = (
            "settings other than the prompt also changed: "
            + ", ".join(confounders)
            + ". Score differences cannot be attributed to the prompt; treat the "
            "per-case numbers below as diagnostics only."
        )
        return RunComparison(
            baseline_run.id, candidate_run.id,
            baseline_run.prompt_version, candidate_run.prompt_version,
            STATUS_INCONCLUSIVE, confounders, cases, note,
        )

    if not cases:
        return RunComparison(
            baseline_run.id, candidate_run.id,
            baseline_run.prompt_version, candidate_run.prompt_version,
            STATUS_INCONCLUSIVE, (), (),
            note="neither run has any results to compare",
        )

    return RunComparison(
        baseline_run.id, candidate_run.id,
        baseline_run.prompt_version, candidate_run.prompt_version,
        _rollup([c.status for c in cases]), (), cases,
    )
