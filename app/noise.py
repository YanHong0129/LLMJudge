"""Measure the noise floor: how much do scores move when nothing changes?

Approach C. Run the same prompt version k times with nothing altered - same
models, same temperature, same cases - and see how far the scores drift anyway.
That drift is the measurement error of the whole pipeline, and a regression
threshold finer than it can only produce false alarms.

Pure functions: no DB, no API. The runner in scripts/measure_noise.py collects
the samples; this module only interprets them.

中文：同一個版本什麼都不改跑 k 次，分數還是會飄，那個飄動就是整套流程的量測誤差。
比它還細的門檻只會製造假警報。

Why the largest observed drop, rather than a percentile or mean + 2 std:
  - A percentile estimated from 5 samples is mostly an artifact of which 5 you
    drew. You cannot estimate a tail from a handful of points.
  - mean + 2*std assumes a roughly normal distribution. Judge scores clump on a
    few values (0.85, 0.9, 1.0), so that assumption is plainly false here.
  - The largest observed drop assumes nothing about shape, and it has a sentence
    you can say out loud: "anything smaller than this, I have observed from
    changing nothing at all."
中文：樣本太少，百分位數和常態假設都站不住腳。用「觀察到的最大落差」不需要任何分布假設。
"""

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

from app.regression import (
    METRIC_EMBEDDING,
    METRIC_KEYWORD,
    METRIC_LLM_JUDGE,
    finished_normally,
    keyword_deadband,
)

# The margin on top of the largest observed drop. This is a judgement call, NOT
# a measurement: k samples systematically underestimate the true spread, because
# the extremes are the values you are least likely to have drawn. 20% is a
# guess at that underestimate - it is the one arbitrary number left in the
# calculation, and it should be labelled as such rather than hidden.
# 中文：這個 1.2 是判斷，不是量出來的。樣本少一定會低估真實散布，這個係數是在補那個低估。
NOISE_MARGIN = 1.2

# Below this many usable samples, report the numbers but refuse to suggest a
# threshold: two points give you a difference, not a spread.
MIN_SAMPLES_FOR_SUGGESTION = 3

# A measured band must never fall below the smallest change the metric can
# actually express. tc002's judge returned exactly 1.00 five times, giving a
# spread of 0.0 and therefore a band of 0.0 - which would make a single rubric
# notch count as a regression. Five identical samples are good evidence that a
# case is stable; they are not proof that the judge can never move one step.
# This is the same quantisation argument already used for keyword match, and the
# number comes from the metric's value range rather than from a guess: the judge
# emits coarse steps like 0.85 / 0.90 / 0.95.
# 中文：量到 0 不代表真的永遠不會動。門檻不能低於這個 metric 表達得出來的最小變化。
METRIC_FLOORS = {METRIC_LLM_JUDGE: 0.05}


@dataclass(frozen=True)
class MetricNoise:
    metric: str
    samples: Tuple[Optional[float], ...]
    n_usable: int
    n_missing: int
    observed_min: Optional[float]
    observed_max: Optional[float]
    largest_drop: Optional[float]
    suggested_deadband: Optional[float]
    is_gate: bool
    note: str = ""


@dataclass(frozen=True)
class CaseNoise:
    test_case_id: str
    metrics: Tuple[MetricNoise, ...]
    n_excluded: int = 0
    note: str = ""


@dataclass(frozen=True)
class NoiseReport:
    prompt_name: str
    prompt_version: str
    n_runs: int
    cases: Tuple[CaseNoise, ...]
    note: str = ""


def _measure(metric: str, samples: Sequence[Optional[float]], is_gate: bool,
             note: str = "") -> MetricNoise:
    usable = [s for s in samples if s is not None]
    n_missing = len(samples) - len(usable)

    if len(usable) < 2:
        return MetricNoise(
            metric, tuple(samples), len(usable), n_missing, None, None, None, None,
            is_gate, note or "fewer than 2 usable samples; nothing to compare",
        )

    lo, hi = min(usable), max(usable)
    # The largest drop between any two runs of the same configuration is exactly
    # max - min: pick the best run as baseline and the worst as candidate.
    # 中文：任兩次之間最大的落差就是 max - min，不用真的兩兩比。
    largest_drop = round(hi - lo, 6)

    suggested = None
    if len(usable) >= MIN_SAMPLES_FOR_SUGGESTION:
        suggested = max(
            round(largest_drop * NOISE_MARGIN, 4), METRIC_FLOORS.get(metric, 0.0)
        )

    if not note and len(usable) < MIN_SAMPLES_FOR_SUGGESTION:
        note = (
            f"only {len(usable)} usable samples; reporting the spread but not "
            f"suggesting a threshold"
        )

    return MetricNoise(
        metric, tuple(samples), len(usable), n_missing, lo, hi, largest_drop,
        suggested, is_gate, note,
    )


def noise_report(
    prompt_name: str,
    prompt_version: str,
    results_by_case: Dict[str, Sequence],
    keywords_by_case: Dict[str, Sequence[str]],
) -> NoiseReport:
    """results_by_case maps a test case id to its RunResult row from each run."""
    cases = []
    for case_id in sorted(results_by_case):
        all_rows = list(results_by_case[case_id])
        # A generation that failed is not a sample of "what this configuration
        # produces when it works". Including it measures the failure rate, not
        # the noise floor - and because a broken answer scores near zero, it
        # inflates the spread enormously. One such row raised a suggested judge
        # threshold from 0.06 to 0.78, which would have made the tool blind.
        # 中文：壞掉的 generation 不是「正常情況下的樣本」。把它算進去量到的是
        # 失敗率不是雜訊，而且會把門檻撐大到整個工具失明。
        rows = [r for r in all_rows if finished_normally(r)]
        n_excluded = len(all_rows) - len(rows)
        kw_band = keyword_deadband(keywords_by_case.get(case_id, ()))
        cases.append(CaseNoise(case_id, (
            _measure(
                METRIC_KEYWORD, [r.score_keyword for r in rows], is_gate=False,
                note=(
                    "diagnostic only; its deadband stays "
                    f"{kw_band if kw_band is None else round(kw_band, 4)} "
                    "(one quantisation step), which is a property of the value "
                    "range rather than of noise"
                ),
            ),
            _measure(METRIC_LLM_JUDGE, [r.score_llm_judge for r in rows], is_gate=True),
            _measure(METRIC_EMBEDDING, [r.score_embedding for r in rows], is_gate=True),
        ), n_excluded, (
            f"{n_excluded} run(s) excluded: the generation did not finish normally"
            if n_excluded else ""
        )))

    n_runs = max((len(c.metrics[0].samples) for c in cases), default=0)
    return NoiseReport(
        prompt_name, prompt_version, n_runs, tuple(cases),
        note=(
            f"{n_runs} same-configuration runs. A spread from this few samples "
            f"supports a range, NOT a p-value - say so rather than implying "
            f"statistical significance."
        ),
    )


@dataclass(frozen=True)
class DeadbandRecord:
    test_case_id: str
    metric: str
    deadband: float
    observed_spread: float
    n_samples: int


def deadband_records(report: NoiseReport) -> Tuple[DeadbandRecord, ...]:
    """Only gate metrics, and only where there were enough usable samples.

    keyword is excluded on purpose: its threshold is one quantisation step of
    k/len(keywords), which follows from the value range and not from noise.
    Measuring it would produce 0.0 and quietly make every lost keyword look
    significant.

    中文：keyword 的門檻來自值域（離散跳動），不是來自雜訊。拿雜訊量測去蓋掉它，
    會量出 0.0，變成掉任何一個關鍵字都算訊號。
    """
    return tuple(
        DeadbandRecord(
            case.test_case_id, m.metric, m.suggested_deadband,
            m.largest_drop, m.n_usable,
        )
        for case in report.cases
        for m in case.metrics
        if m.is_gate and m.suggested_deadband is not None
    )
