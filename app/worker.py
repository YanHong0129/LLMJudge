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
   eval_loop_v2 already spent up to 5 minutes on backoff before giving up, so an
   immediate job-level retry would just hit the same saturated pool again.
"""

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from sqlalchemy import or_
from sqlmodel import Session, select

from app.eval_service import evaluate_test_case
from app.models import Run, RunResult, TestCase
from app.run_status import RUN_COMPLETED, RUN_FAILED, RUN_QUEUED, RUN_RUNNING

logger = logging.getLogger(__name__)

# A run gets this many attempts in total before it is given up on.
MAX_ATTEMPTS = 5
# Job-level backoff, on top of the per-call backoff inside eval_loop_v2.
RETRY_BASE_SECONDS = 60
RETRY_MAX_SECONDS = 3600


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

    FOR UPDATE SKIP LOCKED is what makes this safe with more than one worker:
    each worker locks the row it takes, and others skip past it rather than
    blocking on it or grabbing the same job.

    中文：SKIP LOCKED 讓多個 worker 不會搶到同一筆，也不會互相卡住。
    """
    run = session.exec(
        select(Run)
        .where(
            Run.status == RUN_QUEUED,
            or_(Run.next_attempt_at.is_(None), Run.next_attempt_at <= _utcnow()),
        )
        .order_by(Run.id)
        .limit(1)
        .with_for_update(skip_locked=True)
    ).first()
    if run is None:
        return None

    run.status = RUN_RUNNING
    run.attempts += 1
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


def execute_run(session: Session, run: Run) -> bool:
    """Score every case that does not already have a result for this run."""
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
    run = claim_next_run(session)
    if run is None:
        return False
    execute_run(session, run)
    return True


def drain(session: Session, limit: int = 20) -> int:
    """Process claimable runs until none are due. Used by tests."""
    processed = 0
    while processed < limit and run_once(session):
        processed += 1
    return processed
