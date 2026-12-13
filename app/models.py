from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import ARRAY, JSON, Column, DateTime, String
from sqlmodel import Field, Relationship, SQLModel

from app.regression import CONFOUNDING_FIELDS
from app.run_status import RUN_QUEUED


def same_config(table, source) -> list:
    """WHERE clauses selecting rows of `table` made under `source`'s settings.

    `table` is Run or MetricDeadband; `source` is any row carrying the same
    fields. Built from CONFOUNDING_FIELDS so there is one list of "what else
    must match", not five hand-written copies. The copies are how a setting
    gets added to the comparison but forgotten in the baseline query, or the
    other way round.
    中文：「哪些設定必須一致」只寫在 CONFOUNDING_FIELDS 一個地方，
    不然新增一個設定時，總會有某段查詢忘了改。
    """
    return [getattr(table, field) == getattr(source, field) for field in CONFOUNDING_FIELDS]


def utc_column(*, nullable: bool = False, index: bool = False) -> Column:
    """A timestamptz column.

    A new Column object per call: SQLAlchemy refuses to attach one instance to
    two tables.

    The type carries the meaning. With plain `timestamp`, an aware value written
    to one column and a naive value to another silently produce two different
    time bases in the same row - which is exactly what happened here before
    migration 007.
    中文：型別自己帶時區語意，才不會又出現同一列裡兩種時間基準。
    """
    return Column(DateTime(timezone=True), nullable=nullable, index=index)


class TestCase(SQLModel, table=True):
    id: str = Field(primary_key=True)
    prompt_name: str = Field(index=True)
    input: str
    expected_keywords: List[str] = Field(sa_column=Column(ARRAY(String)))
    reference_answer: str


class Run(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    prompt_name: str = Field(index=True)
    prompt_version: str = Field(index=True)
    prompt_template: str
    gen_model: str
    judge_model: str
    # Which judge instructions score this run (app.evaluator.JUDGE_PROMPT_SHA).
    # The judge model alone does not pin the ruler: on 2026-11-05 the prompt
    # went from "does it cover the reference" to "is it faithful to the source",
    # same model, and the same answer can score 0.9 under one and 0.7 under the
    # other. Stamped when the run is queued, never taken from the caller, and
    # checked again by the worker before it scores (see execute_run).
    # No default on purpose: a default is how a setting stops being recorded.
    # 中文：裁判模型一樣、評分指示不同，就是不同的尺。沒有預設值是刻意的。
    judge_prompt_sha: str = Field(index=True)
    # Generation temperature is a confounding variable for version comparison,
    # so it has to be stored alongside the scores. Without it, a score change
    # observed weeks later cannot be attributed to the prompt rather than to a
    # changed sampling setting.
    # 中文：沒存這欄的話，分數變動分不出是 prompt 改了還是取樣設定改了。
    gen_temperature: float
    # A run that died partway through must not be mistaken for a clean one. The
    # row is created as "running" and only becomes "completed" once every case
    # has scored, so a crash leaves an obviously-unfinished row behind rather
    # than a silently short one.
    # 中文：跑到一半掛掉的 run 不能被當成正常的 run，所以先寫 running，
    # 全部評分完才變 completed。
    status: str = Field(default=RUN_QUEUED, index=True)
    # How many times a worker has picked this run up. Used to stop retrying.
    attempts: int = Field(default=0)
    # When a worker may claim this run again. Set when a retry is scheduled, so
    # a rate-limited run waits instead of being retried immediately into the
    # same saturated pool.
    # 中文：被 rate limit 打掛的 run 要隔一段時間再試，不然只是再撞一次同一個池子。
    next_attempt_at: Optional[datetime] = Field(
        default=None, sa_column=utc_column(nullable=True, index=True)
    )
    # The last failure, kept for the UI and for debugging. Provider error text
    # can carry request details, so what goes here is a short summary, not the
    # raw upstream message.
    last_error: Optional[str] = None
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), sa_column=utc_column()
    )

    results: List["RunResult"] = Relationship(back_populates="run")


class RunResult(SQLModel, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    run_id: int = Field(foreign_key="run.id", index=True)
    test_case_id: str = Field(foreign_key="testcase.id", index=True)
    output: str
    # Why generation stopped. "length" means the answer was cut off, so every
    # score for this row describes a truncated answer rather than the prompt.
    # 中文：generation 被截斷的話，這一列的分數描述的是半截答案，不是 prompt。
    gen_finish_reason: Optional[str] = None
    # What the call cost, per side. Without this there is no way to answer
    # "what does one evaluation run cost" or to compare models on price, which
    # is half of what a multi-model comparison is for.
    # 中文：沒有這些欄位就答不出「跑一次要多少錢」，多模型比較也比不了成本。
    gen_tokens: Optional[int] = None
    gen_prompt_tokens: Optional[int] = None
    gen_completion_tokens: Optional[int] = None
    gen_reasoning_tokens: Optional[int] = None
    gen_cost: Optional[float] = None
    judge_tokens: Optional[int] = None
    judge_prompt_tokens: Optional[int] = None
    judge_completion_tokens: Optional[int] = None
    judge_reasoning_tokens: Optional[int] = None
    judge_cost: Optional[float] = None
    score_keyword: float
    score_llm_judge: Optional[float] = None
    judge_reason: Optional[str] = None
    # Distinguishes "the judge was truncated" from "the judge emitted bad
    # format" — both produce score=None, but the fixes are opposite.
    # 中文：兩者 score 都是 None，但一個要調高 max_tokens、一個要改 judge prompt。
    judge_finish_reason: Optional[str] = None
    # The judge's raw response, kept on success as well as failure: without the
    # original text, re-scoring against a new rubric or measuring judge
    # consistency later means paying for the API calls all over again.
    # 中文：成功也留。沒有原文，之後要重評就只能重打一次 API。
    judge_raw: Optional[str] = None
    score_embedding: float

    run: Run = Relationship(back_populates="results")


class MetricDeadband(SQLModel, table=True):
    """A measured noise floor for one test case and one metric.

    Stored per case because the measurement says noise is a property of the
    case, not of the metric: tc001's embedding drifts 0.121 between identical
    runs while tc002's drifts 0.058.

    It carries the configuration it was measured under for the same reason
    compare_runs refuses to compare across a changed model: a threshold measured
    with one generator does not describe another one's noise.

    中文：雜訊是「每個 case 自己的性質」，不是 metric 的性質。而且量到的門檻只在
    量測當下那組設定下成立，換了模型就不適用。
    """

    id: Optional[int] = Field(default=None, primary_key=True)
    test_case_id: str = Field(foreign_key="testcase.id", index=True)
    metric: str = Field(index=True)
    # Which version this noise was measured from. Measurement showed the noise
    # floor is a property of the prompt too, not only of the case: on tc001 the
    # judge spread was 0.05 for v1 and 0.15 for v2. A vaguer prompt produces
    # more variable answers, so each version carries its own measurement.
    # 中文：prompt 越模糊，輸出越飄。雜訊是「每個版本自己的性質」，要分開存。
    prompt_version: str = Field(index=True)
    deadband: float
    observed_spread: float
    n_samples: int
    gen_model: str
    judge_model: str
    # The judge's spread depends on its instructions too, so a band measured
    # under one judge prompt is not reused under another.
    # 中文：裁判的雜訊也取決於評分指示，換了裁判 prompt 就不能沿用。
    judge_prompt_sha: str
    gen_temperature: float
    measured_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), sa_column=utc_column()
    )


class JudgeCheck(SQLModel, table=True):
    """Whether one judge, with one judge prompt, passed app.judge_check.

    Keyed by model AND prompt fingerprint, like MetricDeadband is keyed by its
    configuration: a check run with one judge prompt says nothing about another.
    And by prompt_name, because the known-bad answers belong to that prompt's
    test cases - a judge that catches a wrong number in a stock summary has not
    been shown to catch anything elsewhere.

    中文：檢驗結果只對「那個裁判模型 + 那段裁判 prompt + 那組 test case」成立。
    """

    id: Optional[int] = Field(default=None, primary_key=True)
    prompt_name: str = Field(index=True)
    judge_model: str = Field(index=True)
    judge_prompt_sha: str = Field(index=True)
    status: str
    note: str = ""
    # The full report (every basic check and every good/bad pair), so a
    # "partial" can be read back as WHICH defects the judge did not see.
    # 中文：整份報告都存，才讀得出 partial 是漏了哪幾種錯。
    report: dict = Field(default_factory=dict, sa_column=Column(JSON))
    n_calls: int
    cost: Optional[float] = None
    checked_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), sa_column=utc_column(index=True)
    )


class PromptSchedule(SQLModel, table=True):
    """Run this prompt version on a repeating interval.

    A scheduled run is not testing the prompt - the prompt does not change on
    its own. It is testing whether the *model* changed underneath it. Free model
    ids rotate and providers swap backends, so the same prompt and the same model
    name can quietly start producing worse answers.
    中文：排程跑的不是 prompt 回歸——prompt 不會自己變。測的是底下的模型偷偷換了。
    """

    id: Optional[int] = Field(default=None, primary_key=True)
    prompt_name: str = Field(index=True)
    prompt_version: str
    prompt_template: str
    interval_seconds: int = Field(default=86_400)
    next_run_at: datetime = Field(sa_column=utc_column(index=True))
    # Runs created before this instant are the reference; runs after it are
    # measured against it.
    #
    # It has to be frozen. If new runs kept joining the baseline, the baseline
    # would drift along with the model and slow drift - the kind most worth
    # catching - would be invisible forever.
    # 中文：基準必須凍結。新 run 一直併進去的話，基準會跟著漂，緩慢的漂移永遠測不到。
    baseline_until: datetime = Field(sa_column=utc_column())
    enabled: bool = Field(default=True, index=True)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), sa_column=utc_column()
    )


class DriftAlert(SQLModel, table=True):
    """One metric on one test case scored worse than the frozen baseline.

    Stored rather than only logged, so "how often did this month regress" is a
    question the data can answer.
    中文：存起來而不是只寫 log，之後才答得出「這個月退步過幾次」。
    """

    id: Optional[int] = Field(default=None, primary_key=True)
    run_id: int = Field(foreign_key="run.id", index=True)
    prompt_name: str = Field(index=True)
    prompt_version: str
    test_case_id: str = Field(foreign_key="testcase.id")
    metric: str
    baseline_score: float
    candidate_score: float
    delta: float
    deadband: float
    band_source: str
    detected_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc), sa_column=utc_column(index=True)
    )
    acknowledged: bool = Field(default=False, index=True)
