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
from app.models import MetricDeadband, Run, RunResult, TestCase
from app.run_status import RUN_COMPLETED, RUN_FAILED, RUN_QUEUED, RUN_RUNNING
from app.worker import (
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
        gen_model="gen-a", judge_model="judge-a", gen_temperature=0.7,
        status=status, **kwargs,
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

    def test_runs_that_are_not_queued_are_ignored(self):
        for status in (RUN_RUNNING, RUN_COMPLETED, RUN_FAILED):
            make_run(self.session, status=status)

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


if __name__ == "__main__":
    unittest.main()
