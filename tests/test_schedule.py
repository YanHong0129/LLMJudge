"""Tests for scheduled runs and drift detection.

中文：排程與模型漂移偵測的測試。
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
from app.models import (
    DriftAlert,
    MetricDeadband,
    PromptSchedule,
    Run,
    RunResult,
    TestCase,
)
from app.eval_service import JUDGE_PROMPT_SHA
from app.run_status import RUN_COMPLETED, RUN_QUEUED
from app.worker import _utcnow, check_for_drift, enqueue_due_schedules

OLD_JUDGE_PROMPT_SHA = "b4d25716a70d"  # the coverage-only judge prompt, before 2026-11-05

PROMPT = "stock-summary"
TEMPLATE = "{input}"


def tearDownModule():
    engine.dispose()


class ScheduleTestCase(unittest.TestCase):
    def setUp(self):
        init_db()
        self.session = Session(engine)
        self.session.add(TestCase(
            id="tc001", prompt_name=PROMPT, input="in",
            expected_keywords=["Meta"], reference_answer="ref",
        ))
        self.session.commit()

    def tearDown(self):
        self.session.close()
        with Session(engine) as s:
            s.exec(delete(DriftAlert))
            s.exec(delete(MetricDeadband))
            s.exec(delete(PromptSchedule))
            s.exec(delete(RunResult))
            s.exec(delete(Run))
            s.exec(delete(TestCase))
            s.commit()

    def add_schedule(self, *, due_in=-1, interval=86_400, enabled=True, baseline_age=60):
        schedule = PromptSchedule(
            prompt_name=PROMPT, prompt_version="v1", prompt_template=TEMPLATE,
            interval_seconds=interval,
            next_run_at=_utcnow() + timedelta(seconds=due_in),
            baseline_until=_utcnow() - timedelta(seconds=baseline_age),
            enabled=enabled,
        )
        self.session.add(schedule)
        self.session.commit()
        self.session.refresh(schedule)
        return schedule

    def add_completed_run(self, *, judge, embedding=0.90, age_seconds=120,
                          judge_prompt_sha=JUDGE_PROMPT_SHA):
        run = Run(
            prompt_name=PROMPT, prompt_version="v1", prompt_template=TEMPLATE,
            gen_model="gen-a", judge_model="judge-a", judge_prompt_sha=judge_prompt_sha,
            gen_temperature=0.7,
            status=RUN_COMPLETED,
            created_at=_utcnow() - timedelta(seconds=age_seconds),
        )
        self.session.add(run)
        self.session.commit()
        self.session.refresh(run)
        self.session.add(RunResult(
            run_id=run.id, test_case_id="tc001", output="x",
            gen_finish_reason="stop", score_keyword=1.0,
            score_llm_judge=judge, score_embedding=embedding,
        ))
        self.session.commit()
        return run


class TestEnqueueingDueSchedules(ScheduleTestCase):
    def test_a_due_schedule_becomes_a_queued_run(self):
        self.add_schedule(due_in=-1)

        self.assertEqual(enqueue_due_schedules(self.session), 1)

        run = self.session.exec(select(Run)).one()
        self.assertEqual(run.status, RUN_QUEUED)
        self.assertEqual(run.prompt_version, "v1")

    def test_a_schedule_that_is_not_due_does_nothing(self):
        self.add_schedule(due_in=3600)

        self.assertEqual(enqueue_due_schedules(self.session), 0)

    def test_a_disabled_schedule_does_nothing(self):
        self.add_schedule(due_in=-1, enabled=False)

        self.assertEqual(enqueue_due_schedules(self.session), 0)

    def test_it_does_not_catch_up_after_downtime(self):
        """A worker offline for a week should run once on its return, not seven
        times into a rate-limited free tier.

        中文：停機一週不該一口氣補跑七次。
        """
        schedule = self.add_schedule(due_in=-7 * 86_400, interval=86_400)

        enqueue_due_schedules(self.session)

        self.assertEqual(len(self.session.exec(select(Run)).all()), 1)
        self.session.refresh(schedule)
        self.assertGreater(schedule.next_run_at, _utcnow() + timedelta(seconds=86_000))


class TestDriftDetection(ScheduleTestCase):
    def add_band(self, deadband=0.06, metric="llm_judge", judge_prompt_sha=JUDGE_PROMPT_SHA):
        self.session.add(MetricDeadband(
            test_case_id="tc001", metric=metric, prompt_version="v1",
            deadband=deadband, observed_spread=deadband / 1.2, n_samples=5,
            gen_model="gen-a", judge_model="judge-a", judge_prompt_sha=judge_prompt_sha,
            gen_temperature=0.7,
        ))
        self.session.commit()

    def test_a_drop_past_the_tolerance_raises_an_alert(self):
        self.add_schedule()
        self.add_band()
        for _ in range(3):
            self.add_completed_run(judge=0.90)
        today = self.add_completed_run(judge=0.60, age_seconds=0)

        raised = check_for_drift(self.session, today)

        self.assertEqual(raised, 1)
        alert = self.session.exec(select(DriftAlert)).one()
        self.assertEqual(alert.metric, "llm_judge")
        self.assertEqual(alert.run_id, today.id)
        self.assertAlmostEqual(alert.delta, -0.30)

    def test_a_drop_inside_the_tolerance_raises_nothing(self):
        self.add_schedule()
        self.add_band()
        for _ in range(3):
            self.add_completed_run(judge=0.90)
        today = self.add_completed_run(judge=0.87, age_seconds=0)

        self.assertEqual(check_for_drift(self.session, today), 0)

    def test_runs_after_the_freeze_never_join_the_baseline(self):
        """The whole feature depends on this.

        If new runs kept joining the baseline, the baseline would drift along
        with the model and slow drift would be invisible forever - which is
        exactly the drift most worth catching.

        中文：新的 run 併進基準的話，基準會跟著模型一起漂，緩慢漂移永遠測不到。
        """
        self.add_schedule(baseline_age=60)
        self.add_band()
        for _ in range(3):
            self.add_completed_run(judge=0.90, age_seconds=120)   # before the freeze
        for _ in range(5):
            self.add_completed_run(judge=0.60, age_seconds=10)    # after it
        today = self.add_completed_run(judge=0.60, age_seconds=0)

        raised = check_for_drift(self.session, today)

        # Baseline is still 0.90. Had the five newer runs been pooled in, the
        # median would have moved to 0.60 and today would look fine.
        self.assertEqual(raised, 1)
        self.assertAlmostEqual(self.session.exec(select(DriftAlert)).one().baseline_score, 0.90)

    def test_no_schedule_means_no_baseline_and_no_alerts(self):
        self.add_band()
        for _ in range(3):
            self.add_completed_run(judge=0.90)
        today = self.add_completed_run(judge=0.10, age_seconds=0)

        self.assertEqual(check_for_drift(self.session, today), 0)

    def test_nothing_before_the_freeze_means_no_alerts(self):
        """A schedule with an empty baseline must stay silent, not guess."""
        self.add_schedule(baseline_age=3600)
        self.add_band()
        today = self.add_completed_run(judge=0.10, age_seconds=0)

        self.assertEqual(check_for_drift(self.session, today), 0)

    def test_the_alert_records_which_threshold_was_used(self):
        """A measured threshold and a fallback are not equally trustworthy."""
        self.add_schedule()
        self.add_band()
        for _ in range(3):
            self.add_completed_run(judge=0.90)
        today = self.add_completed_run(judge=0.60, age_seconds=0)

        check_for_drift(self.session, today)

        self.assertEqual(self.session.exec(select(DriftAlert)).one().band_source, "measured")

    def test_a_baseline_scored_by_another_judge_prompt_is_not_a_baseline(self):
        """Drift detection reads a drop as "the model changed underneath". A
        judge prompt edit would look exactly like that, and every scheduled
        prompt would raise an alert the day the judge got stricter.

        中文：裁判 prompt 改嚴格，看起來就跟模型偷偷變差一模一樣，會讓每個排程都誤報。
        """
        self.add_schedule()
        self.add_band()
        for _ in range(3):
            self.add_completed_run(judge=0.90, judge_prompt_sha=OLD_JUDGE_PROMPT_SHA)
        today = self.add_completed_run(judge=0.60, age_seconds=0)

        self.assertEqual(check_for_drift(self.session, today), 0)

    def test_a_band_measured_under_another_judge_prompt_is_not_used(self):
        self.add_schedule()
        self.add_band(judge_prompt_sha=OLD_JUDGE_PROMPT_SHA)
        for _ in range(3):
            self.add_completed_run(judge=0.90)
        today = self.add_completed_run(judge=0.60, age_seconds=0)

        check_for_drift(self.session, today)

        self.assertEqual(self.session.exec(select(DriftAlert)).one().band_source, "default")


class TestScheduledRunsRecordTheJudgePrompt(ScheduleTestCase):
    def test_a_scheduled_run_records_todays_judge_prompt(self):
        self.add_schedule(due_in=-1)

        enqueue_due_schedules(self.session)

        self.assertEqual(self.session.exec(select(Run)).one().judge_prompt_sha, JUDGE_PROMPT_SHA)


if __name__ == "__main__":
    unittest.main()
