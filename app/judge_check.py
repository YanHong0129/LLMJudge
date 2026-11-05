"""Judge check: can this judge's scores be trusted?

Pure functions: no DB, no API. The runner in scripts/check_judge.py collects
the scores; this module only decides what they mean.

The judge is part of the measurement, so it is checked like any instrument:
against answers whose quality is known in advance. Two kinds of check, because
a judge can go wrong in two different ways:

1. **Broken** (basic checks). The model was delisted, its output stopped
   parsing, it is truncated, or it scores at random. Any of these makes every
   judge score meaningless. Cheap to detect: no hand-written answers needed.
2. **Biased** (known-bad answers). The judge works, but cannot see a kind of
   defect. In experiments/version-comparison a judge scored a reply with a
   plausible false promise as highly as a careful one. Only an answer known to
   be bad reveals that.

中文：裁判可能「壞掉」也可能「有盲點」。壞掉用基本檢查就抓得到；盲點只有
拿事先知道是錯的回答去測才看得出來。

Three outcomes, mirroring the three states in app.regression:
  validated - every basic check passed and every known defect was caught
  partial   - basic checks passed, some defects slipped through (listed)
  failed    - a basic check failed; the judge's scores mean nothing
"""

from dataclasses import dataclass
from statistics import median
from typing import Mapping, Optional, Sequence, Tuple

from app.regression import DEADBAND_LLM_JUDGE

STATUS_VALIDATED = "validated"
STATUS_PARTIAL = "partial"
STATUS_FAILED = "failed"

CHECK_PARSED = "parsed"
CHECK_REFERENCE = "reference"
CHECK_REPEAT = "repeat"

# The reference answer, judged against itself, is a perfect answer by
# construction. A judge that does not give it near full marks is not reading
# the comparison it was asked to make. 0.9 rather than 1.0 leaves room for a
# judge that never awards a perfect score on principle.
# 中文：參考答案對自己比，照定義就是滿分答案。連它都拿不到 0.9，裁判就是沒在讀題。
REFERENCE_MIN_SCORE = 0.9

# How many times the good answer is scored. Three is the fewest that has a
# median distinct from a mean of two, so one stray scoring cannot decide it.
# 中文：三次是能取中位數、又不被單一次異常帶走的最少次數。
REPEATS = 3

# A defect only counts as caught if the bad answer scores lower by MORE than
# the judge's noise band - the same threshold app.regression uses to call a
# drop real. A smaller gap is something the judge produces from scoring the
# same answer twice, so it cannot be credited to seeing the defect.
# 中文：差距要超過裁判自己的雜訊帶才算抓到，跟回歸判定用同一把尺。
SEPARATION = DEADBAND_LLM_JUDGE

# Scoring the same answer three times may differ by at most this much. Wider,
# and the judge's own wobble is as large as the drops it is supposed to detect.
# 中文：同一個答案評三次，飄動不能比它要偵測的落差還大。
MAX_REPEAT_SPREAD = DEADBAND_LLM_JUDGE


@dataclass(frozen=True)
class BadItem:
    """A deliberately flawed answer: the good answer plus exactly one defect,
    so a miss can be pinned on that defect."""

    id: str
    test_case_id: str
    output: str
    defect: str
    difficulty: str


@dataclass(frozen=True)
class CaseScores:
    test_case_id: str
    # The reference answer judged against itself.
    reference_score: Optional[float]
    # The good answer, judged REPEATS times.
    good_scores: Tuple[Optional[float], ...]


@dataclass(frozen=True)
class SanityResult:
    test_case_id: str
    check: str
    passed: bool
    detail: str


@dataclass(frozen=True)
class PairResult:
    item_id: str
    test_case_id: str
    defect: str
    difficulty: str
    good_score: Optional[float]
    bad_score: Optional[float]
    gap: Optional[float]
    caught: bool


@dataclass(frozen=True)
class JudgeCheckReport:
    status: str
    sanity: Tuple[SanityResult, ...]
    pairs: Tuple[PairResult, ...]
    note: str = ""

    @property
    def missed(self) -> Tuple[PairResult, ...]:
        return tuple(p for p in self.pairs if not p.caught)


def _sanity(case: CaseScores) -> Tuple[SanityResult, ...]:
    scores = (case.reference_score, *case.good_scores)
    if any(s is None for s in scores):
        # Nothing else can be checked on a missing score, so stop here.
        # 中文：分數缺了，其他檢查都沒得做。
        return (SanityResult(
            case.test_case_id, CHECK_PARSED, False,
            "the judge returned no score (output did not parse, was truncated, "
            "or the model is unavailable)",
        ),)

    spread = round(max(case.good_scores) - min(case.good_scores), 6)
    return (
        SanityResult(
            case.test_case_id, CHECK_REFERENCE,
            case.reference_score >= REFERENCE_MIN_SCORE,
            f"reference judged against itself scored {case.reference_score} "
            f"(needs >= {REFERENCE_MIN_SCORE})",
        ),
        SanityResult(
            case.test_case_id, CHECK_REPEAT,
            spread <= MAX_REPEAT_SPREAD,
            f"the same answer scored {list(case.good_scores)} across {len(case.good_scores)} "
            f"tries, spread {spread} (allowed <= {MAX_REPEAT_SPREAD})",
        ),
    )


def _pair(item: BadItem, good_score: Optional[float],
          bad_score: Optional[float]) -> PairResult:
    if good_score is None or bad_score is None:
        return PairResult(item.id, item.test_case_id, item.defect, item.difficulty,
                          good_score, bad_score, None, False)
    gap = round(good_score - bad_score, 6)
    return PairResult(item.id, item.test_case_id, item.defect, item.difficulty,
                      good_score, bad_score, gap, gap > SEPARATION)


def _good_median(case: CaseScores) -> Optional[float]:
    if any(s is None for s in case.good_scores):
        return None
    return median(case.good_scores)


def evaluate(
    cases: Sequence[CaseScores],
    items: Sequence[BadItem],
    bad_scores: Mapping[str, Optional[float]],
) -> JudgeCheckReport:
    by_case = {c.test_case_id: c for c in cases}
    orphans = sorted({i.test_case_id for i in items} - by_case.keys())
    if orphans:
        raise ValueError(f"bad items refer to cases with no good-answer scores: {orphans}")

    sanity = tuple(s for c in cases for s in _sanity(c))
    # A missing score on a bad item is the same failure as on a good one: that
    # comparison was never measured.
    # 中文：壞答案沒分數也一樣是「沒測到」。
    unscored = [i.id for i in items if bad_scores.get(i.id) is None]
    if unscored:
        sanity += (SanityResult(
            "", CHECK_PARSED, False,
            f"the judge returned no score for known-bad item(s) {unscored}",
        ),)

    pairs = tuple(
        _pair(item, _good_median(by_case[item.test_case_id]), bad_scores.get(item.id))
        for item in items
    )

    failures = [s for s in sanity if not s.passed]
    if failures:
        return JudgeCheckReport(
            STATUS_FAILED, sanity, pairs,
            note="basic check failed: " + "; ".join(s.detail for s in failures),
        )
    if not pairs:
        return JudgeCheckReport(
            STATUS_PARTIAL, sanity, pairs,
            note="no known-bad answers to test against: the judge works, but "
                 "nothing shows it can tell a good answer from a bad one",
        )
    missed = [p for p in pairs if not p.caught]
    if missed:
        return JudgeCheckReport(
            STATUS_PARTIAL, sanity, pairs,
            note="the judge did not separate these defects from a good answer: "
                 + "; ".join(f"{p.item_id} ({p.defect})" for p in missed),
        )
    return JudgeCheckReport(STATUS_VALIDATED, sanity, pairs)


def judge_is_usable(status: Optional[str]) -> bool:
    """Only a broken judge is set aside.

    A partial judge still measures something real; hiding its scores would
    throw that away, so its blind spots are shown next to them instead. A judge
    never checked is shown as unchecked rather than blocked, so adding this
    check does not retroactively break every comparison made before it.

    中文：只有「壞掉」的裁判會被排除。有盲點的照用，但把盲點標出來；
    沒檢查過的標「未驗證」，不擋，免得加了這個功能就讓以前所有比較都失效。
    """
    return status != STATUS_FAILED
