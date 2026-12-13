"""Tests for the queue worker: claiming, retrying, and giving up.

中文：測試 worker 怎麼領工作、怎麼排重試、什麼時候放棄。
"""

import os

os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://localhost/llmjudge_test"
)

import unittest
from datetime import timedelta

from sqlmodel import Session, delete, select

from app.db import engine, init_db
from app.eval_service import JUDGE_PROMPT_SHA
from app.models import MetricDeadband, Run, RunResult, TestCase
from app.run_status import RUN_COMPLETED, RUN_FAILED, RUN_QUEUED, RUN_RUNNING
from app.worker import (
    LEASE_SECONDS,
    MAX_ATTEMPTS,
    RETRY_BASE_SECONDS,
    RETRY_MAX_SECONDS,
    _schedule_retry,
    _utcnow,
    claim_next_run,
)


def tearDownModule():
    engine.dispose()


def make_run(session, status=RUN_QUEUED, **kwargs):
    run = Run(
        prompt_name="stock-summary", prompt_version="v1", prompt_template="{input}",
        gen_model="gen-a", judge_model="judge-a", judge_prompt_sha=JUDGE_PROMPT_SHA,
        gen_temperature=0.7, status=status, **kwargs,
    )
    session.add(run)
    session.commit()
    session.refresh(run)
    return run


class WorkerTestCase(unittest.TestCase):
    def setUp(self):
        init_db()
        self.session = Session(engine)

    def tearDown(self):
        self.session.close()
        with Session(engine) as s:
            s.exec(delete(MetricDeadband))
            s.exec(delete(RunResult))
            s.exec(delete(Run))
            s.exec(delete(TestCase))
            s.commit()


class TestClaiming(WorkerTestCase):
    def test_claiming_marks_it_running_and_counts_the_attempt(self):
        run = make_run(self.session)

        claimed = claim_next_run(self.session)

        self.assertEqual(claimed.id, run.id)
        self.assertEqual(claimed.status, RUN_RUNNING)
        self.assertEqual(claimed.attempts, 1)

    def test_a_run_scheduled_for_later_is_not_claimed_yet(self):
        """A rate-limited run must wait, not be retried straight back into the
        same saturated pool.

        中文：被 rate limit 打掛的 run 要等，不能馬上再撞同一個池子。
        """
        make_run(self.session, next_attempt_at=_utcnow() + timedelta(minutes=30))

        self.assertIsNone(claim_next_run(self.session))

    def test_a_run_whose_retry_is_due_is_claimed(self):
        make_run(self.session, next_attempt_at=_utcnow() - timedelta(seconds=1))

        self.assertIsNotNone(claim_next_run(self.session))

    def test_finished_runs_are_never_claimed(self):
        for status in (RUN_COMPLETED, RUN_FAILED):
            make_run(self.session, status=status)

        self.assertIsNone(claim_next_run(self.session))

    def test_a_run_under_a_live_lease_is_left_alone(self):
        """Someone else is working on it; taking it would score every case twice.

        中文：租約還沒過期表示有人在跑，搶走會把每個 case 重算一次、重複花額度。
        """
        make_run(
            self.session,
            status=RUN_RUNNING,
            next_attempt_at=_utcnow() + timedelta(seconds=LEASE_SECONDS),
        )

        self.assertIsNone(claim_next_run(self.session))

    def test_an_empty_queue_returns_nothing(self):
        self.assertIsNone(claim_next_run(self.session))


class TestRetryScheduling(WorkerTestCase):
    def test_the_delay_grows_with_each_attempt(self):
        run = make_run(self.session)
        delays = []

        for attempt in range(1, 4):
            run.attempts = attempt
            _schedule_retry(self.session, run, RuntimeError("429"))
            delays.append((run.next_attempt_at - _utcnow()).total_seconds())

        self.assertEqual(run.status, RUN_QUEUED)
        self.assertLess(delays[0], delays[1])
        self.assertLess(delays[1], delays[2])
        self.assertAlmostEqual(delays[0], RETRY_BASE_SECONDS, delta=5)

    def test_the_delay_is_capped(self):
        run = make_run(self.session)
        run.attempts = MAX_ATTEMPTS - 1

        _schedule_retry(self.session, run, RuntimeError("429"))

        delay = (run.next_attempt_at - _utcnow()).total_seconds()
        self.assertLessEqual(delay, RETRY_MAX_SECONDS + 5)

    def test_it_gives_up_after_the_attempt_limit(self):
        run = make_run(self.session)
        run.attempts = MAX_ATTEMPTS

        _schedule_retry(self.session, run, RuntimeError("429"))

        self.assertEqual(run.status, RUN_FAILED)
        self.assertIsNone(run.next_attempt_at, "a failed run must not be re-claimed")
        self.assertIn("gave up", run.last_error)

    def test_only_the_exception_type_is_stored(self):
        """Upstream error text can carry request details; it belongs in the log.

        中文：provider 的錯誤訊息可能夾帶請求內容，只留類型，細節寫 log。
        """
        run = make_run(self.session)
        run.attempts = 1

        _schedule_retry(self.session, run, RuntimeError("401 invalid key sk-secret-xyz"))

        self.assertIn("RuntimeError", run.last_error)
        self.assertNotIn("sk-secret", run.last_error)

    def test_a_retrying_run_goes_back_to_the_queue(self):
        run = make_run(self.session, status=RUN_RUNNING)
        run.attempts = 1

        _schedule_retry(self.session, run, RuntimeError("429"))

        self.assertEqual(run.status, RUN_QUEUED)
        claimed = claim_next_run(self.session)
        self.assertIsNone(claimed, "not until its scheduled time")


class TestTimestampsShareOneTimeBase(unittest.TestCase):
    """Every timestamp is timezone-aware UTC, in every column.

    This regressed once: created_at was written from an aware value and
    next_attempt_at from a naive one, into `timestamp without time zone`
    columns. The row then held local time in one column and UTC in the other -
    8 hours apart on this machine - and the dashboard showed a retry time that
    far off.

    中文：同一列裡曾經一個欄位存本地時間、一個存 UTC，差 8 小時。
    """

    def setUp(self):
        init_db()
        self.session = Session(engine)

    def tearDown(self):
        self.session.close()
        with Session(engine) as s:
            s.exec(delete(Run))
            s.commit()

    def test_every_timestamp_carries_an_offset(self):
        run = make_run(self.session, next_attempt_at=_utcnow())
        self.session.expire_all()
        stored = self.session.get(Run, run.id)

        self.assertIsNotNone(stored.created_at.tzinfo, "created_at lost its offset")
        self.assertIsNotNone(stored.next_attempt_at.tzinfo, "next_attempt_at lost its offset")

    def test_the_two_columns_agree_on_what_now_means(self):
        """Written moments apart, so anything near 8 hours means a mixed base."""
        run = make_run(self.session, next_attempt_at=_utcnow())
        self.session.expire_all()
        stored = self.session.get(Run, run.id)

        drift = abs((stored.next_attempt_at - stored.created_at).total_seconds())
        self.assertLess(drift, 60, "created_at and next_attempt_at use different time bases")

    def test_a_scheduled_retry_lands_in_the_future(self):
        run = make_run(self.session)
        run.attempts = 1

        _schedule_retry(self.session, run, RuntimeError("429"))

        self.assertGreater(run.next_attempt_at, _utcnow())


class TestLease(WorkerTestCase):
    """A worker that is killed cannot tidy up, so the claim has to expire itself.

    This was a real orphan: run 635 sat in `running` with no worker alive and
    nothing able to reclaim it.

    中文：worker 被砍掉沒辦法自己收尾，租約必須會自己過期。
    """

    def test_claiming_sets_a_lease_in_the_future(self):
        make_run(self.session)

        claimed = claim_next_run(self.session)

        self.assertGreater(claimed.next_attempt_at, _utcnow())

    def test_an_expired_lease_is_reclaimed(self):
        make_run(
            self.session,
            status=RUN_RUNNING,
            attempts=1,
            next_attempt_at=_utcnow() - timedelta(seconds=1),
        )

        claimed = claim_next_run(self.session)

        self.assertIsNotNone(claimed, "a dead worker's run must be recoverable")
        self.assertEqual(claimed.attempts, 2, "taking over counts as an attempt")

    def test_a_running_run_with_no_lease_is_treated_as_abandoned(self):
        """Every claim sets a lease, so a row without one predates this and
        will never be finished by anyone."""
        make_run(self.session, status=RUN_RUNNING, next_attempt_at=None)

        self.assertIsNotNone(claim_next_run(self.session))

    def test_taking_over_eventually_gives_up(self):
        """Otherwise a run that kills every worker loops forever, burning API
        quota on each pass before crashing again.

        中文：不計數的話，會讓 worker 一領就死的那筆資料變成無限迴圈。
        """
        make_run(
            self.session,
            status=RUN_RUNNING,
            attempts=MAX_ATTEMPTS - 1,
            next_attempt_at=_utcnow() - timedelta(seconds=1),
        )

        claimed = claim_next_run(self.session)
        self.assertEqual(claimed.attempts, MAX_ATTEMPTS)

        _schedule_retry(self.session, claimed, RuntimeError("crash"))
        self.assertEqual(claimed.status, RUN_FAILED)

    def test_the_lease_outlasts_the_longest_possible_run(self):
        """A lease shorter than the work means two workers score the same cases.

        The worst case is every test case spending the full per-call deadline on
        both its generation and its judge call.

        中文：租約比工作還短的話，會有兩個 worker 同時跑同一筆，額度白花一倍。
        """
        from app.evaluator import RETRY_DEADLINE_SECONDS

        cases_per_prompt = 2
        worst_case = cases_per_prompt * 2 * RETRY_DEADLINE_SECONDS

        self.assertGreater(LEASE_SECONDS, worst_case)


if __name__ == "__main__":
    unittest.main()
