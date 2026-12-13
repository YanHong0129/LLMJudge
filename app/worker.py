"""Background worker: claims queued runs from Postgres and executes them.

Postgres is the queue rather than Redis/Celery. The volume is tiny, the status
machine already existed, and keeping the queue in the same database as the
results means claiming a job and recording its output share one transaction.

中文：用現成的 Postgres 當佇列，不用多一個服務，而且 claim 和寫結果在同一個交易裡。

Two failure behaviours worth knowing:

1. A retry resumes; it does not restart. Results already scored for that run are
   kept and skipped. Real case: run 624 finished tc001 and then died on tc002 -
   those API calls were already paid for, and on a shared free tier they are
   expensive to repeat.
   中文：重試只補沒跑完的 case，已經花掉額度換來的分數不重跑。

2. The retry delay is measured in minutes, not seconds. The API-level retry in
   app.evaluator already spent up to 5 minutes on backoff before giving up, so an
   immediate job-level retry would just hit the same saturated pool again.
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import and_, or_
from sqlmodel import Session, select

from app import evaluator
from app.eval_service import evaluate_test_case
from app.evaluator import RETRY_DEADLINE_SECONDS
from app.models import (
    DriftAlert, MetricDeadband, PromptSchedule, Run, RunResult, TestCase, same_config,
)
from app.regression import (
    STATUS_REGRESSED,
    aggregate_results,
    compare_runs,
    effective_deadbands,
)
from app.run_status import RUN_COMPLETED, RUN_FAILED, RUN_QUEUED, RUN_RUNNING

logger = logging.getLogger(__name__)

# A run gets this many attempts in total before it is given up on.
MAX_ATTEMPTS = 5
# Job-level backoff, on top of the per-call backoff inside app.evaluator.
RETRY_BASE_SECONDS = 60
RETRY_MAX_SECONDS = 3600

# How long a claim is good for. A worker that is killed cannot tidy up after
# itself, so the claim has to expire on its own or the run sits in `running`
# forever with nothing able to reclaim it. SQS calls this a visibility timeout.
#
# It must exceed the longest a run can legitimately take, or a worker still
# working will have its job taken by another and both will score the same cases:
#   cases x 2 calls x RETRY_DEADLINE_SECONDS = 2 x 2 x 300 = 1200s
# 1800 leaves margin. Raise it if a prompt grows past a handful of test cases -
# test_the_lease_outlasts_the_longest_possible_run fails if it stops being true.
# 中文：worker 被砍掉沒辦法自己收尾，所以租約要會自己過期。
# 但租約必須比一次 run 最久可能跑的時間還長，否則會被別人搶走造成重複計費。
LEASE_SECONDS = 1800


def _utcnow() -> datetime:
    """Timezone-aware UTC.

    It used to strip the offset to match a naive column, which left the table
    holding local time in one column and UTC in another. The columns are
    timestamptz since migration 007, so the offset stays on.
    中文：以前為了配合 naive 欄位把時區拿掉，結果同一列出現兩種時間基準。
    """
    return datetime.now(timezone.utc)


def claim_next_run(session: Session) -> Optional[Run]:
    """Take one claimable run, marking it running so nobody else takes it.

    Claimable means either queued and due, or running on a lease that has
    expired - the second is how work is recovered from a worker that died.

    FOR UPDATE SKIP LOCKED is what makes this safe with more than one worker:
    each worker locks the row it takes, and others skip past it rather than
    blocking on it or grabbing the same job.

    中文：SKIP LOCKED 讓多個 worker 不會搶到同一筆，也不會互相卡住。
    """
    now = _utcnow()
    run = session.exec(
        select(Run)
        .where(
            or_(
                # waiting to be run, or waiting out a scheduled retry
                and_(
                    Run.status == RUN_QUEUED,
                    or_(Run.next_attempt_at.is_(None), Run.next_attempt_at <= now),
                ),
                # claimed by a worker that never came back. A missing deadline
                # counts as expired: every claim sets one, so a `running` row
                # without a lease predates this and cannot be waited on.
                # 中文：running 但沒有租約的是舊資料，等它也等不到，直接視為過期。
                and_(
                    Run.status == RUN_RUNNING,
                    or_(Run.next_attempt_at.is_(None), Run.next_attempt_at <= now),
                ),
            )
        )
        .order_by(Run.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    ).first()
    if run is None:
        return None

    run.status = RUN_RUNNING
    run.attempts += 1
    # While a run is `running`, this column holds the lease deadline rather than
    # a retry time. The two readings never overlap because they belong to
    # different statuses, and reusing the column keeps the claim a single
    # indexed comparison.
    # 中文：running 時這個欄位是租約到期時間，queued 時是下次重試時間，
    # 靠 status 區分，兩者不會同時成立。
    run.next_attempt_at = now + timedelta(seconds=LEASE_SECONDS)
    session.add(run)
    session.commit()
    session.refresh(run)
    return run


def _schedule_retry(session: Session, run: Run, exc: Exception) -> None:
    # Only the exception type is stored. Upstream error text can carry request
    # details, so the full error goes to the log instead.
    # 中文：完整錯誤只寫 log，DB 和 API 回應只留錯誤類型。
    summary = type(exc).__name__
    logger.exception("run %s attempt %s failed", run.id, run.attempts)

    if run.attempts >= MAX_ATTEMPTS:
        run.status = RUN_FAILED
        run.next_attempt_at = None
        run.last_error = f"{summary} (gave up after {run.attempts} attempts)"
    else:
        delay = min(RETRY_BASE_SECONDS * 2 ** (run.attempts - 1), RETRY_MAX_SECONDS)
        run.status = RUN_QUEUED
        run.next_attempt_at = _utcnow() + timedelta(seconds=delay)
        run.last_error = f"{summary} (attempt {run.attempts}, retrying in {delay}s)"

    session.add(run)
    session.commit()


def _fail_permanently(session: Session, run: Run, reason: str) -> None:
    """Give up on a run without retrying: the next attempt would be identical."""
    logger.error("run %s failed permanently: %s", run.id, reason)
    run.status = RUN_FAILED
    run.next_attempt_at = None
    run.last_error = reason
    session.add(run)
    session.commit()


def execute_run(session: Session, run: Run) -> bool:
    """Score every case that does not already have a result for this run."""
    # The run says which judge prompt scores it; the code holds the one that
    # actually will. They differ when the judge prompt was edited while the run
    # waited in the queue, or between a run's first attempt and its resume -
    # and a resumed run would then mix cases scored under two prompts. Scoring
    # anyway would store numbers under a fingerprint that did not produce them.
    # Re-queue the prompt version instead, so it gets today's fingerprint.
    # 中文：run 記的裁判 prompt 跟程式裡的不一樣（排隊或續跑期間改過），
    # 照跑就會留下不實的指紋，續跑還會一個 run 混兩種裁判。重新排一次就好。
    if run.judge_prompt_sha != evaluator.JUDGE_PROMPT_SHA:
        _fail_permanently(session, run, (
            f"judge prompt changed since this run was queued "
            f"({run.judge_prompt_sha} -> {evaluator.JUDGE_PROMPT_SHA}); "
            "queue the version again to score it under the current judge prompt"
        ))
        return False

    test_cases = session.exec(
        select(TestCase).where(TestCase.prompt_name == run.prompt_name)
    ).all()
    already_scored = {
        r.test_case_id
        for r in session.exec(select(RunResult).where(RunResult.run_id == run.id))
    }
    pending = [tc for tc in test_cases if tc.id not in already_scored]

    try:
        for test_case in pending:
            scored = evaluate_test_case(
                test_case,
                run.prompt_template,
                # The configuration is pinned on the run row, so a resumed run
                # keeps using the models it started with even if the defaults
                # have since changed.
                # 中文：設定固定在 run 這一列上，續跑不會混到新的預設模型。
                run.gen_model,
                run.judge_model,
                run.gen_temperature,
            )
            session.add(RunResult(run_id=run.id, **scored))
            # Commit per case: resuming depends on finished work being durable.
            session.commit()
    except Exception as exc:
        _schedule_retry(session, run, exc)
        return False

    run.status = RUN_COMPLETED
    run.next_attempt_at = None
    run.last_error = None
    session.add(run)
    session.commit()
    return True


def run_once(session: Session) -> bool:
    """Claim and execute at most one run. Returns False when nothing is due."""
    enqueue_due_schedules(session)

    run = claim_next_run(session)
    if run is None:
        return False

    if execute_run(session, run):
        check_for_drift(session, run)
    return True


def drain(session: Session, limit: int = 20) -> int:
    """Process claimable runs until none are due. Used by tests."""
    processed = 0
    while processed < limit and run_once(session):
        processed += 1
    return processed


# ---------------------------------------------------------------------------
# Scheduling
# ---------------------------------------------------------------------------
def enqueue_due_schedules(session: Session) -> int:
    """Turn every schedule that is due into a queued run.

    The worker is already polling, so the schedule check rides along with it
    rather than needing its own service.

    中文：worker 本來就在輪詢，排程檢查順手跟著做，不用另外開一個服務。
    """
    now = _utcnow()
    due = session.exec(
        select(PromptSchedule).where(
            PromptSchedule.enabled.is_(True),
            PromptSchedule.next_run_at <= now,
        )
    ).all()

    for schedule in due:
        session.add(Run(
            prompt_name=schedule.prompt_name,
            prompt_version=schedule.prompt_version,
            prompt_template=schedule.prompt_template,
            gen_model=evaluator.GEN_MODEL,
            judge_model=evaluator.JUDGE_MODEL,
            judge_prompt_sha=evaluator.JUDGE_PROMPT_SHA,
            gen_temperature=evaluator.GEN_TEMPERATURE,
            status=RUN_QUEUED,
        ))
        # Advance from now rather than from the previous due time: a worker that
        # was offline for a week should run once on its return, not seven times
        # in a row against a rate-limited free tier.
        # 中文：從現在往後排，而不是補跑。停機一週不該一口氣補跑七次。
        schedule.next_run_at = now + timedelta(seconds=schedule.interval_seconds)
        session.add(schedule)

    if due:
        session.commit()
    return len(due)


# ---------------------------------------------------------------------------
# Drift detection
# ---------------------------------------------------------------------------
def _frozen_baseline_runs(session: Session, run: Run, baseline_until: datetime):
    """Completed runs of this version from before the baseline was frozen.

    Same configuration only, for the same reason compare_runs refuses to
    compare across a changed model: runs made with a different generator do not
    describe the same thing. That includes the judge prompt - a stricter judge
    would otherwise read as "the model got worse" on every schedule at once.
    中文：裁判 prompt 改嚴格，會被誤讀成「模型變差」，所以基準也要同一段裁判 prompt。
    """
    return session.exec(
        select(Run).where(
            Run.prompt_name == run.prompt_name,
            Run.prompt_version == run.prompt_version,
            Run.status == RUN_COMPLETED,
            Run.created_at < baseline_until,
            *same_config(Run, run),
        ).order_by(Run.id)
    ).all()


def check_for_drift(session: Session, run: Run) -> int:
    """Compare a finished run against its version's frozen baseline.

    The prompt did not change and the model name did not change, so a drop here
    means the model itself did - the provider swapped a backend, or the same id
    now points at something else.
    中文：prompt 沒變、模型名稱也沒變，分數卻掉了，那就是模型本身變了。
    """
    schedule = session.exec(
        select(PromptSchedule).where(
            PromptSchedule.prompt_name == run.prompt_name,
            PromptSchedule.prompt_version == run.prompt_version,
        )
    ).first()
    if schedule is None:
        return 0  # nothing has declared a baseline for this version

    baseline_runs = _frozen_baseline_runs(session, run, schedule.baseline_until)
    if not baseline_runs:
        return 0

    def aggregated(runs):
        by_case: dict = {}
        for one in runs:
            for res in session.exec(select(RunResult).where(RunResult.run_id == one.id)):
                by_case.setdefault(res.test_case_id, []).append(res)
        return [a for a in (aggregate_results(rows) for rows in by_case.values()) if a]

    keywords = {
        tc.id: tc.expected_keywords
        for tc in session.exec(
            select(TestCase).where(TestCase.prompt_name == run.prompt_name)
        )
    }
    measured = session.exec(
        select(MetricDeadband).where(
            MetricDeadband.prompt_version == run.prompt_version,
            *same_config(MetricDeadband, run),
        ).order_by(MetricDeadband.measured_at)
    ).all()
    bands: dict = {}
    for row in measured:
        bands.setdefault(row.test_case_id, {})[row.metric] = row.deadband

    comparison = compare_runs(
        baseline_runs[-1],
        run,
        aggregated(baseline_runs),
        aggregated([run]),
        keywords,
        effective_deadbands(bands, bands),
    )

    raised = 0
    for case in comparison.cases:
        for metric in case.metrics:
            if not metric.is_gate or metric.status != STATUS_REGRESSED:
                continue
            session.add(DriftAlert(
                run_id=run.id,
                prompt_name=run.prompt_name,
                prompt_version=run.prompt_version,
                test_case_id=case.test_case_id,
                metric=metric.metric,
                baseline_score=metric.baseline,
                candidate_score=metric.candidate,
                delta=metric.delta,
                deadband=metric.deadband,
                band_source=metric.band_source,
            ))
            raised += 1

    if raised:
        session.commit()
        logger.warning(
            "run %s drifted from the %s baseline: %d metric(s) below tolerance",
            run.id, run.prompt_version, raised,
        )
    return raised
