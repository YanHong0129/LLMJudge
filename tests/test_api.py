import os

os.environ.setdefault("OPENROUTER_API_KEY", "test-key")

# Point at a SEPARATE database before anything imports app.db.
# tearDown deletes every row in these tables, so pointing the suite at the real
# database would destroy real evaluation history every time the tests run - and
# that history is expensive: it is paid-for API calls that cannot be regenerated
# cheaply under a shared rate limit.
# load_dotenv() does not override variables that are already set, so assigning
# here wins over any DATABASE_URL in .env.
# 中文：測試的 teardown 會清空資料表，指向正式資料庫等於每跑一次測試就把
# 花 API 額度換來的歷史紀錄刪光。所以測試必須用另一個資料庫。
os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://localhost/llmjudge_test"
)

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from sqlmodel import Session, delete, select

from app.db import engine
from app.main import app
from app.models import (
    DriftAlert, JudgeCheck, MetricDeadband, PromptSchedule, Run, RunResult, TestCase,
)
from app.eval_service import GEN_MODEL, JUDGE_MODEL, JUDGE_PROMPT_SHA
from app.run_status import RUN_COMPLETED, RUN_FAILED, RUN_QUEUED
from app.worker import MAX_ATTEMPTS, drain

# The fingerprint of the judge prompt used until 2026-11-05 ("does the output
# cover the reference"), before the source text and faithfulness rules were
# added. A real value, so these tests describe the change that actually happened.
# 中文：2026-11-05 之前那段只問「涵蓋」的裁判 prompt 的指紋。
OLD_JUDGE_PROMPT_SHA = "b4d25716a70d"


def mark_scored_by_old_judge_prompt(version):
    """Pretend this version's runs were scored before the judge prompt changed.

    Done in the database rather than through the API on purpose: the API always
    stamps today's prompt, which is the whole point. Old rows are the only way
    a run with another fingerprint exists.
    中文：API 只會蓋上「現在的」指紋，舊指紋只會出現在舊資料裡，所以直接改 DB。
    """
    with Session(engine) as s:
        for run in s.exec(select(Run).where(Run.prompt_version == version)):
            run.judge_prompt_sha = OLD_JUDGE_PROMPT_SHA
            s.add(run)
        s.commit()


def tearDownModule():
    # Without this, psycopg complains at GC time: "connection deleted while
    # still open".
    engine.dispose()

def drain_queue():
    """Run the worker until the queue is empty.

    POST /runs only enqueues now, so a test that wants results has to run the
    worker. Calling the real worker rather than faking it means these tests
    still cover the path production uses.

    中文：POST /runs 現在只排隊，測試要拿到結果就得真的跑 worker。
    """
    with Session(engine) as session:
        return drain(session)


TC_PAYLOAD = {
    "id": "tc001",
    "prompt_name": "stock-summary",
    "input": "Meta 公布 2026 年第二季財報",
    "expected_keywords": ["Meta"],
    "reference_answer": "Meta 財報摘要",
}


class TestAPI(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()

    def tearDown(self):
        self.client.__exit__(None, None, None)
        with Session(engine) as s:
            s.exec(delete(RunResult))
            s.exec(delete(Run))
            s.exec(delete(TestCase))
            s.commit()

    def test_create_test_case_then_reject_duplicate(self):
        r = self.client.post("/test-cases", json=TC_PAYLOAD)
        self.assertEqual(r.status_code, 201)

        dup = self.client.post("/test-cases", json=TC_PAYLOAD)
        self.assertEqual(dup.status_code, 409)

    def test_run_with_unknown_prompt_name_is_404(self):
        r = self.client.post(
            "/runs",
            json={
                "prompt_name": "does-not-exist",
                "prompt_version": "v1",
                "prompt_template": "{input}",
            },
        )
        self.assertEqual(r.status_code, 404)

    @patch("app.worker.evaluate_test_case")
    def test_run_scores_each_test_case_and_filters_by_version(self, mock_eval):
        mock_eval.return_value = {
            "test_case_id": "tc001",
            "output": "fake output",
            "score_keyword": 1.0,
            "score_llm_judge": 0.9,
            "judge_reason": "looks fine",
            "score_embedding": 0.8,
        }
        self.client.post("/test-cases", json=TC_PAYLOAD)

        r = self.client.post(
            "/runs",
            json={
                "prompt_name": "stock-summary",
                "prompt_version": "v1",
                "prompt_template": "用一句話總結：{input}",
            },
        )
        self.assertEqual(r.status_code, 202)
        self.assertEqual(r.json()["status"], RUN_QUEUED)
        drain_queue()
        self.assertEqual(mock_eval.call_count, 1)

        run_id = r.json()["run_id"]
        detail = self.client.get(f"/runs/{run_id}").json()
        self.assertEqual(detail["run"]["status"], RUN_COMPLETED)
        self.assertEqual(len(detail["results"]), 1)

        matching = self.client.get("/runs", params={"prompt_version": "v1"})
        self.assertEqual(len(matching.json()), 1)

        other_version = self.client.get("/runs", params={"prompt_version": "v2"})
        self.assertEqual(other_version.json(), [])


def scored(judge, embedding, keyword=1.0):
    return {
        "test_case_id": "tc001",
        "output": "fake output",
        "score_keyword": keyword,
        "score_llm_judge": judge,
        "judge_reason": "looks fine",
        "judge_finish_reason": "stop",
        "judge_raw": '{"score": 0.9, "reason": "looks fine"}',
        "gen_tokens": 120,
        "gen_prompt_tokens": 30,
        "gen_completion_tokens": 90,
        "gen_reasoning_tokens": 0,
        "gen_cost": 0.0,
        "judge_tokens": 240,
        "judge_prompt_tokens": 60,
        "judge_completion_tokens": 180,
        "judge_reasoning_tokens": 180,
        "judge_cost": 0.0,
        "score_embedding": embedding,
    }


class TestDiffEndpoint(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()
        self.client.post("/test-cases", json=TC_PAYLOAD)

    def tearDown(self):
        self.client.__exit__(None, None, None)
        with Session(engine) as s:
            s.exec(delete(RunResult))
            s.exec(delete(Run))
            s.exec(delete(TestCase))
            s.commit()

    def _create_run(self, version, mock_eval, payload, **overrides):
        mock_eval.return_value = payload
        body = {
            "prompt_name": "stock-summary",
            "prompt_version": version,
            "prompt_template": "{input}",
            **overrides,
        }
        r = self.client.post("/runs", json=body)
        self.assertEqual(r.status_code, 202)
        drain_queue()

    @patch("app.worker.evaluate_test_case")
    def test_diff_reports_regression_between_versions(self, mock_eval):
        self._create_run("v1", mock_eval, scored(judge=0.9, embedding=0.90))
        self._create_run("v2", mock_eval, scored(judge=0.3, embedding=0.40))

        r = self.client.get(
            "/runs/diff",
            params={"prompt_name": "stock-summary", "baseline": "v1", "candidate": "v2"},
        )
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "regressed")
        self.assertEqual(body["cases"][0]["test_case_id"], "tc001")

    @patch("app.worker.evaluate_test_case")
    def test_diff_flags_model_change_as_inconclusive(self, mock_eval):
        self._create_run("v1", mock_eval, scored(judge=0.9, embedding=0.90))
        self._create_run(
            "v2", mock_eval, scored(judge=0.3, embedding=0.40), gen_model="other-model"
        )

        body = self.client.get(
            "/runs/diff",
            params={"prompt_name": "stock-summary", "baseline": "v1", "candidate": "v2"},
        ).json()
        self.assertEqual(body["status"], "inconclusive")
        self.assertIn("gen_model", body["confounders"])

    def test_diff_with_unknown_version_is_404(self):
        r = self.client.get(
            "/runs/diff",
            params={"prompt_name": "stock-summary", "baseline": "v1", "candidate": "v9"},
        )
        self.assertEqual(r.status_code, 404)


class TestPersistence(unittest.TestCase):
    """The point of migration 001 was recording provenance. Prove it is recorded.

    中文：migration 001 就是為了記錄 provenance，這裡證明真的有寫進去。
    """

    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()
        self.client.post("/test-cases", json=TC_PAYLOAD)

    def tearDown(self):
        self.client.__exit__(None, None, None)
        with Session(engine) as s:
            s.exec(delete(RunResult))
            s.exec(delete(Run))
            s.exec(delete(TestCase))
            s.commit()

    @patch("app.worker.evaluate_test_case")
    def test_provenance_columns_are_written_to_the_database(self, mock_eval):
        mock_eval.return_value = scored(judge=0.9, embedding=0.9)
        self.client.post(
            "/runs",
            json={
                "prompt_name": "stock-summary",
                "prompt_version": "v1",
                "prompt_template": "{input}",
                "gen_temperature": 0.3,
            },
        )
        drain_queue()

        with Session(engine) as s:
            run = s.exec(select(Run)).one()
            result = s.exec(select(RunResult)).one()

        self.assertEqual(run.gen_temperature, 0.3)
        self.assertEqual(result.judge_finish_reason, "stop")
        self.assertEqual(result.judge_raw, '{"score": 0.9, "reason": "looks fine"}')
        self.assertEqual(result.gen_tokens, 120)
        self.assertEqual(result.gen_prompt_tokens, 30)
        self.assertEqual(result.judge_completion_tokens, 180)
        self.assertEqual(result.judge_reasoning_tokens, 180)
        self.assertEqual(result.gen_cost, 0.0)

    @patch("app.worker.evaluate_test_case")
    def test_temperature_is_passed_through_to_the_scorer(self, mock_eval):
        mock_eval.return_value = scored(judge=0.9, embedding=0.9)
        self.client.post(
            "/runs",
            json={
                "prompt_name": "stock-summary",
                "prompt_version": "v1",
                "prompt_template": "{input}",
                "gen_temperature": 0.25,
            },
        )
        drain_queue()

        self.assertEqual(mock_eval.call_args.args[-1], 0.25)

    def test_run_records_which_judge_prompt_will_score_it(self):
        """Without this, a run scored months ago cannot say which judge
        instructions produced its numbers, and a later prompt edit silently
        changes the ruler between baseline and candidate.

        中文：沒記錄的話，舊 run 說不出自己是被哪段裁判 prompt 打分的。
        """
        self.client.post("/runs", json={
            "prompt_name": "stock-summary", "prompt_version": "v1",
            "prompt_template": "{input}",
        })

        with Session(engine) as s:
            run = s.exec(select(Run)).one()

        self.assertEqual(run.judge_prompt_sha, JUDGE_PROMPT_SHA)

    def test_the_judge_prompt_cannot_be_chosen_by_the_caller(self):
        """The judge prompt is code, not a request parameter: a run claiming a
        prompt the worker does not have would be scored by a different one."""
        self.client.post("/runs", json={
            "prompt_name": "stock-summary", "prompt_version": "v1",
            "prompt_template": "{input}", "judge_prompt_sha": "0" * 12,
        })

        with Session(engine) as s:
            run = s.exec(select(Run)).one()

        self.assertEqual(run.judge_prompt_sha, JUDGE_PROMPT_SHA)

    def test_empty_expected_keywords_is_rejected(self):
        """Otherwise keyword scoring divides by zero on every later run."""
        r = self.client.post(
            "/test-cases", json={**TC_PAYLOAD, "id": "tc-empty", "expected_keywords": []}
        )

        self.assertEqual(r.status_code, 422)


class TestRunSelection(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()
        self.client.post("/test-cases", json=TC_PAYLOAD)

    def tearDown(self):
        self.client.__exit__(None, None, None)
        with Session(engine) as s:
            s.exec(delete(RunResult))
            s.exec(delete(Run))
            s.exec(delete(TestCase))
            s.commit()

    def _create_run(self, version, mock_eval, payload, **overrides):
        mock_eval.return_value = payload
        r = self.client.post(
            "/runs",
            json={
                "prompt_name": "stock-summary",
                "prompt_version": version,
                "prompt_template": "{input}",
                **overrides,
            },
        )
        self.assertEqual(r.status_code, 202)
        drain_queue()

    @patch("app.worker.evaluate_test_case")
    def test_diff_pools_every_completed_run_of_a_version(self, mock_eval):
        """A single run is one noisy sample: identical runs were measured
        differing by more than the regression threshold, so whichever finished
        last would decide the verdict.

        中文：單一次 run 是一個雜訊樣本，會變成「誰最後跑完誰決定結果」。
        """
        self._create_run("v1", mock_eval, scored(judge=0.9, embedding=0.90))
        self._create_run("v2", mock_eval, scored(judge=0.9, embedding=0.90))
        self._create_run("v2", mock_eval, scored(judge=0.9, embedding=0.90))
        self._create_run("v2", mock_eval, scored(judge=0.2, embedding=0.30))  # outlier

        body = self.client.get(
            "/runs/diff",
            params={"prompt_name": "stock-summary", "baseline": "v1", "candidate": "v2"},
        ).json()

        self.assertEqual(body["candidate_runs_pooled"], 3)
        self.assertEqual(body["baseline_runs_pooled"], 1)
        # median of (0.9, 0.9, 0.2) is 0.9: one bad run does not decide the verdict
        self.assertEqual(body["status"], "pass")

    @patch("app.worker.evaluate_test_case")
    def test_changed_judge_model_is_also_a_confounder(self, mock_eval):
        self._create_run("v1", mock_eval, scored(judge=0.9, embedding=0.90))
        self._create_run(
            "v2", mock_eval, scored(judge=0.2, embedding=0.30), judge_model="other-judge"
        )

        body = self.client.get(
            "/runs/diff",
            params={"prompt_name": "stock-summary", "baseline": "v1", "candidate": "v2"},
        ).json()

        self.assertEqual(body["status"], "inconclusive")
        self.assertIn("judge_model", body["confounders"])

    @patch("app.worker.evaluate_test_case")
    def test_changed_judge_prompt_is_also_a_confounder(self, mock_eval):
        """The 2026-11-05 case: v1 was scored by the coverage-only judge prompt,
        v2 by the faithfulness one. Same judge model, so the old check let it
        through and reported the change of ruler as a regression.

        中文：同一個裁判模型、不同裁判 prompt，舊的檢查放行，把換尺當成退步。
        """
        self._create_run("v1", mock_eval, scored(judge=0.9, embedding=0.90))
        mark_scored_by_old_judge_prompt("v1")
        self._create_run("v2", mock_eval, scored(judge=0.7, embedding=0.90))

        body = self.client.get(
            "/runs/diff",
            params={"prompt_name": "stock-summary", "baseline": "v1", "candidate": "v2"},
        ).json()

        self.assertEqual(body["status"], "inconclusive")
        self.assertEqual(body["confounders"], ["judge_prompt_sha"])

    @patch("app.worker.evaluate_test_case")
    def test_runs_scored_by_another_judge_prompt_are_not_pooled(self, mock_eval):
        """A median across two judge prompts is the middle of two rulers."""
        self._create_run("v1", mock_eval, scored(judge=0.2, embedding=0.90))
        mark_scored_by_old_judge_prompt("v1")
        self._create_run("v1", mock_eval, scored(judge=0.9, embedding=0.90))
        self._create_run("v2", mock_eval, scored(judge=0.9, embedding=0.90))

        body = self.client.get(
            "/runs/diff",
            params={"prompt_name": "stock-summary", "baseline": "v1", "candidate": "v2"},
        ).json()

        self.assertEqual(body["baseline_runs_pooled"], 1)
        self.assertEqual(body["status"], "pass")

    @patch("app.worker.evaluate_test_case")
    def test_listing_runs_without_filters_returns_everything(self, mock_eval):
        self._create_run("v1", mock_eval, scored(judge=0.9, embedding=0.90))
        self._create_run("v2", mock_eval, scored(judge=0.8, embedding=0.85))

        self.assertEqual(len(self.client.get("/runs").json()), 2)


class TestRunFailureHandling(unittest.TestCase):
    """A run that dies partway through must not look like this version's result.

    中文：跑到一半掛掉的 run 不能被當成這個版本的結果。
    """

    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()
        self.client.post("/test-cases", json=TC_PAYLOAD)
        self.client.post("/test-cases", json={**TC_PAYLOAD, "id": "tc002"})

    def tearDown(self):
        self.client.__exit__(None, None, None)
        with Session(engine) as s:
            s.exec(delete(RunResult))
            s.exec(delete(Run))
            s.exec(delete(TestCase))
            s.commit()

    @patch("app.worker.evaluate_test_case")
    def test_failure_midway_keeps_partial_results_and_schedules_a_retry(self, mock_eval):
        mock_eval.side_effect = [
            scored(judge=0.9, embedding=0.9),
            RuntimeError("429 rate limit exceeded"),
        ]

        self.client.post(
            "/runs",
            json={"prompt_name": "stock-summary", "prompt_version": "v1",
                  "prompt_template": "{input}"},
        )
        drain_queue()

        with Session(engine) as s:
            run = s.exec(select(Run)).one()
            results = s.exec(select(RunResult)).all()

        self.assertEqual(run.status, RUN_QUEUED, "still has attempts left")
        self.assertEqual(run.attempts, 1)
        self.assertIsNotNone(run.next_attempt_at, "a retry must be scheduled")
        self.assertEqual(len(results), 1, "the case that did score must be kept")

    @patch("app.worker.evaluate_test_case")
    def test_a_retry_only_scores_the_cases_that_are_missing(self, mock_eval):
        """The API calls already paid for must not be spent again.

        中文：已經花掉額度換來的分數不重跑。
        """
        mock_eval.side_effect = [
            scored(judge=0.9, embedding=0.9),
            RuntimeError("429 rate limit exceeded"),
        ]
        self.client.post(
            "/runs",
            json={"prompt_name": "stock-summary", "prompt_version": "v1",
                  "prompt_template": "{input}"},
        )
        drain_queue()

        # make the retry due now, then let the worker pick it up again
        with Session(engine) as s:
            run = s.exec(select(Run)).one()
            run.next_attempt_at = None
            s.add(run)
            s.commit()

        mock_eval.side_effect = None
        mock_eval.return_value = scored(judge=0.8, embedding=0.8)
        drain_queue()

        with Session(engine) as s:
            run = s.exec(select(Run)).one()
            results = s.exec(select(RunResult)).all()

        self.assertEqual(run.status, RUN_COMPLETED)
        self.assertEqual(len(results), 2)
        self.assertEqual(mock_eval.call_count, 3, "2 before the failure, 1 after")

    @patch("app.worker.evaluate_test_case")
    def test_upstream_error_text_is_not_stored_or_served(self, mock_eval):
        """Provider errors can carry request details, so only the type is kept."""
        mock_eval.side_effect = RuntimeError("401 invalid api key sk-secret-abc123")

        r = self.client.post(
            "/runs",
            json={"prompt_name": "stock-summary", "prompt_version": "v1",
                  "prompt_template": "{input}"},
        )
        drain_queue()

        detail = self.client.get(f"/runs/{r.json()['run_id']}").text
        with Session(engine) as s:
            last_error = s.exec(select(Run)).one().last_error

        self.assertNotIn("sk-secret", detail)
        self.assertNotIn("sk-secret", last_error)
        self.assertIn("RuntimeError", last_error)

    @patch("app.worker.evaluate_test_case")
    def test_a_successful_run_is_marked_completed(self, mock_eval):
        mock_eval.return_value = scored(judge=0.9, embedding=0.9)

        self.client.post(
            "/runs",
            json={"prompt_name": "stock-summary", "prompt_version": "v1",
                  "prompt_template": "{input}"},
        )
        drain_queue()

        with Session(engine) as s:
            self.assertEqual(s.exec(select(Run)).one().status, RUN_COMPLETED)

    @patch("app.worker.evaluate_test_case")
    def test_diff_ignores_a_failed_run_and_uses_the_last_completed_one(self, mock_eval):
        """Without this the newest v2 run would be the failed one, and every
        diff would return inconclusive until a human noticed.

        中文：沒有這個過濾的話，最新的 v2 會是失敗那次，diff 會永遠 inconclusive。
        """
        mock_eval.return_value = scored(judge=0.9, embedding=0.90)
        self.client.post("/runs", json={"prompt_name": "stock-summary",
                                        "prompt_version": "v1", "prompt_template": "{input}"})
        self.client.post("/runs", json={"prompt_name": "stock-summary",
                                        "prompt_version": "v2", "prompt_template": "{input}"})
        drain_queue()

        mock_eval.side_effect = [scored(judge=0.9, embedding=0.9),
                                 RuntimeError("429 rate limit exceeded")]
        failed = self.client.post("/runs", json={"prompt_name": "stock-summary",
                                                 "prompt_version": "v2", "prompt_template": "{input}"})
        drain_queue()
        with Session(engine) as s:
            broken = s.get(Run, failed.json()["run_id"])
            self.assertNotEqual(broken.status, RUN_COMPLETED)

        body = self.client.get(
            "/runs/diff",
            params={"prompt_name": "stock-summary", "baseline": "v1", "candidate": "v2"},
        ).json()

        self.assertEqual(body["status"], "pass")

    @patch("app.worker.evaluate_test_case")
    def test_a_run_queued_under_another_judge_prompt_is_failed_not_scored(self, mock_eval):
        """The run row promises which judge prompt scores it; the worker holds
        the one actually in the code. If the code changed while the run sat in
        the queue (or between a run's first attempt and its resume), scoring it
        would record numbers under a fingerprint that did not produce them.

        Failed rather than retried: the next attempt runs the same code.
        中文：run 排隊期間程式改了裁判 prompt，照跑就會記錄一個不實的指紋。
        重試也沒用，下一次跑的還是同一份程式碼，所以直接判失敗。
        """
        mock_eval.return_value = scored(judge=0.9, embedding=0.9)
        self.client.post("/runs", json={"prompt_name": "stock-summary",
                                        "prompt_version": "v1", "prompt_template": "{input}"})
        mark_scored_by_old_judge_prompt("v1")

        drain_queue()

        with Session(engine) as s:
            run = s.exec(select(Run)).one()
            results = s.exec(select(RunResult)).all()
        self.assertEqual(run.status, RUN_FAILED)
        self.assertEqual(run.attempts, 1, "no retry: nothing would be different")
        self.assertIn("judge prompt", run.last_error)
        self.assertEqual(results, [])
        mock_eval.assert_not_called()


class TestNoDuplicatedModelConfig(unittest.TestCase):
    """Model IDs must have exactly one definition.

    Free model IDs rotate. When they were duplicated in the request schema, the
    constants got updated and the schema did not, so every default run requested
    a retired model and 404'd.

    中文：免費模型 ID 會輪替，設定抄成兩份就一定會漂移。
    """

    def test_request_defaults_track_the_constants(self):
        from app import evaluator
        from app.routers.runs import RunCreate

        payload = RunCreate(
            prompt_name="p", prompt_version="v1", prompt_template="{input}"
        )

        self.assertEqual(payload.gen_model, evaluator.GEN_MODEL)
        self.assertEqual(payload.judge_model, evaluator.JUDGE_MODEL)
        self.assertEqual(payload.gen_temperature, evaluator.GEN_TEMPERATURE)

    def test_generator_and_judge_are_different_models(self):
        """Self-preference bias: a model grading its own output favours it."""
        from app import evaluator

        self.assertNotEqual(evaluator.GEN_MODEL, evaluator.JUDGE_MODEL)


class TestStabilityIsReported(unittest.TestCase):
    """Spread is shown in the report but never gates the verdict.

    中文：穩定性只記錄不判定。
    """

    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()
        self.client.post("/test-cases", json=TC_PAYLOAD)

    def tearDown(self):
        self.client.__exit__(None, None, None)
        with Session(engine) as s:
            s.exec(delete(MetricDeadband))
            s.exec(delete(RunResult))
            s.exec(delete(Run))
            s.exec(delete(TestCase))
            s.commit()

    @patch("app.worker.evaluate_test_case")
    def test_diff_reports_each_version_spread(self, mock_eval):
        for version, judge in (("v1", 0.9), ("v2", 0.9)):
            mock_eval.return_value = scored(judge=judge, embedding=0.9)
            self.client.post("/runs", json={
                "prompt_name": "stock-summary", "prompt_version": version,
                "prompt_template": "{input}"})
            drain_queue()

        with Session(engine) as s:
            for version, spread in (("v1", 0.05), ("v2", 0.15)):
                s.add(MetricDeadband(
                    test_case_id="tc001", metric="llm_judge", prompt_version=version,
                    deadband=spread * 1.2, observed_spread=spread, n_samples=5,
                    gen_model=GEN_MODEL, judge_model=JUDGE_MODEL,
                    judge_prompt_sha=JUDGE_PROMPT_SHA, gen_temperature=0.7,
                ))
            s.commit()

        body = self.client.get("/runs/diff", params={
            "prompt_name": "stock-summary", "baseline": "v1", "candidate": "v2"}).json()

        stability = body["stability"]["tc001"]["llm_judge"]
        self.assertAlmostEqual(stability["baseline_spread"], 0.05)
        self.assertAlmostEqual(stability["candidate_spread"], 0.15)
        # reported, but the verdict is unaffected: the medians are identical
        self.assertEqual(body["status"], "pass")

    @patch("app.worker.evaluate_test_case")
    def test_a_noise_band_measured_under_another_judge_prompt_is_not_used(self, mock_eval):
        """The judge's noise is a property of its instructions too: the
        faithfulness prompt asks for more judgement than the coverage one. A
        band measured under the old prompt says nothing about the new one, so
        the case falls back to the conservative default.

        中文：雜訊帶也是在某段裁判 prompt 下量的，換了 prompt 就不適用，退回保底值。
        """
        for version in ("v1", "v2"):
            mock_eval.return_value = scored(judge=0.9, embedding=0.9)
            self.client.post("/runs", json={
                "prompt_name": "stock-summary", "prompt_version": version,
                "prompt_template": "{input}"})
            drain_queue()

        with Session(engine) as s:
            for version in ("v1", "v2"):
                s.add(MetricDeadband(
                    test_case_id="tc001", metric="llm_judge", prompt_version=version,
                    deadband=0.06, observed_spread=0.05, n_samples=5,
                    gen_model=GEN_MODEL, judge_model=JUDGE_MODEL,
                    judge_prompt_sha=OLD_JUDGE_PROMPT_SHA, gen_temperature=0.7,
                ))
            s.commit()

        body = self.client.get("/runs/diff", params={
            "prompt_name": "stock-summary", "baseline": "v1", "candidate": "v2"}).json()

        judge = next(m for m in body["cases"][0]["metrics"] if m["metric"] == "llm_judge")
        self.assertEqual(judge["band_source"], "default")
        self.assertEqual(body["stability"], {})


class TestApiServesOffsets(unittest.TestCase):
    """Timestamps must reach the browser with an offset.

    Without one, JavaScript's Date() reads them as local time, which is how the
    dashboard came to show a retry 8 hours out.

    中文：沒有時區標記的話，瀏覽器會當成本地時間解析，重試時間就差 8 小時。
    """

    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()
        self.client.post("/test-cases", json=TC_PAYLOAD)

    def tearDown(self):
        self.client.__exit__(None, None, None)
        with Session(engine) as s:
            s.exec(delete(RunResult))
            s.exec(delete(Run))
            s.exec(delete(TestCase))
            s.commit()

    def test_created_at_is_serialised_with_a_timezone(self):
        r = self.client.post("/runs", json={
            "prompt_name": "stock-summary", "prompt_version": "v1",
            "prompt_template": "{input}"})
        detail = self.client.get(f"/runs/{r.json()['run_id']}").json()

        created_at = detail["run"]["created_at"]
        self.assertTrue(
            created_at.endswith("Z") or "+" in created_at[10:] or "-" in created_at[10:],
            f"no timezone offset in {created_at!r}",
        )


class TestSchedulesAndAlerts(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()
        self.client.post("/test-cases", json=TC_PAYLOAD)

    def tearDown(self):
        self.client.__exit__(None, None, None)
        with Session(engine) as s:
            s.exec(delete(DriftAlert))
            s.exec(delete(PromptSchedule))
            s.exec(delete(RunResult))
            s.exec(delete(Run))
            s.exec(delete(TestCase))
            s.commit()

    def schedule_body(self, **overrides):
        return {
            "prompt_name": "stock-summary", "prompt_version": "v1",
            "prompt_template": "{input}", **overrides,
        }

    @patch("app.worker.evaluate_test_case")
    def test_creating_a_schedule_reports_how_big_the_baseline_is(self, mock_eval):
        mock_eval.return_value = scored(judge=0.9, embedding=0.9)
        for _ in range(2):
            self.client.post("/runs", json=self.schedule_body())
            drain_queue()

        r = self.client.post("/schedules", json=self.schedule_body())

        self.assertEqual(r.status_code, 201)
        self.assertEqual(r.json()["baseline_runs"], 2)

    def test_a_schedule_with_no_baseline_says_so_instead_of_failing_quietly(self):
        """It would otherwise run forever and never be able to detect anything.

        中文：沒有基準的排程會一直跑卻永遠測不出東西，必須講明白。
        """
        r = self.client.post("/schedules", json=self.schedule_body())

        self.assertEqual(r.json()["baseline_runs"], 0)
        self.assertIn("cannot be detected", r.json()["note"])

    def test_scheduling_the_same_version_twice_is_rejected(self):
        self.client.post("/schedules", json=self.schedule_body())

        duplicate = self.client.post("/schedules", json=self.schedule_body())

        self.assertEqual(duplicate.status_code, 409)

    def test_alerts_can_be_filtered_and_acknowledged(self):
        self.client.post("/runs", json=self.schedule_body())
        with Session(engine) as s:
            run = s.exec(select(Run)).one()
            s.add(DriftAlert(
                run_id=run.id, prompt_name="stock-summary", prompt_version="v1",
                test_case_id="tc001", metric="llm_judge",
                baseline_score=0.9, candidate_score=0.6, delta=-0.3,
                deadband=0.06, band_source="measured",
            ))
            s.commit()

        open_alerts = self.client.get("/alerts", params={"acknowledged": False}).json()
        self.assertEqual(len(open_alerts), 1)

        alert_id = open_alerts[0]["id"]
        self.assertEqual(
            self.client.post(f"/alerts/{alert_id}/acknowledge").status_code, 200
        )

        self.assertEqual(
            len(self.client.get("/alerts", params={"acknowledged": False}).json()), 0
        )
        self.assertEqual(
            len(self.client.get("/alerts", params={"acknowledged": True}).json()), 1,
            "acknowledging must keep the row, not delete the history",
        )


class TestDiffCarriesThePrompts(unittest.TestCase):
    """The verdict is meaningless without the text it was about.

    中文：不知道比的是哪兩段 prompt，判定結果就沒有意義。
    """

    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()
        self.client.post("/test-cases", json=TC_PAYLOAD)

    def tearDown(self):
        self.client.__exit__(None, None, None)
        with Session(engine) as s:
            s.exec(delete(RunResult))
            s.exec(delete(Run))
            s.exec(delete(TestCase))
            s.commit()

    @patch("app.worker.evaluate_test_case")
    def test_the_diff_reports_both_templates(self, mock_eval):
        mock_eval.return_value = scored(judge=0.9, embedding=0.9)
        for version, template in (("v1", "summarise: {input}"), ("v2", "briefly: {input}")):
            self.client.post("/runs", json={
                "prompt_name": "stock-summary", "prompt_version": version,
                "prompt_template": template})
            drain_queue()

        body = self.client.get("/runs/diff", params={
            "prompt_name": "stock-summary", "baseline": "v1", "candidate": "v2"}).json()

        self.assertEqual(body["baseline_template"], "summarise: {input}")
        self.assertEqual(body["candidate_template"], "briefly: {input}")


class TestUserWrittenPrompts(unittest.TestCase):
    """Guards that only matter once people can type their own prompts.

    中文：開放使用者自己打 prompt 之後才會踩到的地雷。
    """

    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()
        self.client.post("/test-cases", json=TC_PAYLOAD)

    def tearDown(self):
        self.client.__exit__(None, None, None)
        with Session(engine) as s:
            s.exec(delete(RunResult))
            s.exec(delete(Run))
            s.exec(delete(TestCase))
            s.commit()

    def queue(self, version, template):
        return self.client.post("/runs", json={
            "prompt_name": "stock-summary", "prompt_version": version,
            "prompt_template": template,
        })

    def test_a_prompt_without_input_is_refused(self):
        """It would format to itself: the model never receives the test case,
        invents an answer, and the scores measure the invention.

        中文：模型收不到測資卻照樣被打分，而且不會有任何錯誤。
        """
        r = self.queue("v3", "用一句話總結這篇股票新聞")

        self.assertEqual(r.status_code, 422)
        self.assertIn("{input}", r.json()["detail"])

    def test_an_unknown_placeholder_is_refused_before_queueing(self):
        r = self.queue("v3", "總結 {news}：{input}")

        self.assertEqual(r.status_code, 422)
        with Session(engine) as s:
            self.assertEqual(len(s.exec(select(Run)).all()), 0, "nothing should be queued")

    def test_reusing_a_version_for_different_text_is_refused(self):
        """Otherwise two different prompts are pooled into one median.

        中文：不擋的話，兩段不同的 prompt 會被平均成同一個數字。
        """
        self.assertEqual(self.queue("v1", "A: {input}").status_code, 202)

        clash = self.queue("v1", "B: {input}")

        self.assertEqual(clash.status_code, 409)
        self.assertIn("own version name", clash.json()["detail"])

    def test_rerunning_the_same_version_with_the_same_text_still_works(self):
        """Pooling depends on it: that is how a version accumulates samples."""
        self.assertEqual(self.queue("v1", "A: {input}").status_code, 202)

        self.assertEqual(self.queue("v1", "A: {input}").status_code, 202)

    def test_a_new_version_name_is_accepted(self):
        self.assertEqual(self.queue("v1", "A: {input}").status_code, 202)

        self.assertEqual(self.queue("terse", "B: {input}").status_code, 202)


class TestDiffReportsTheJudgeCheck(unittest.TestCase):
    """The verdict carries whether its judge was checked, and a judge that
    failed its check does not get to decide the verdict."""

    PARAMS = {"prompt_name": "stock-summary", "baseline": "v1", "candidate": "v2"}

    def setUp(self):
        self.client = TestClient(app)
        self.client.__enter__()
        self.client.post("/test-cases", json=TC_PAYLOAD)

    def tearDown(self):
        self.client.__exit__(None, None, None)
        with Session(engine) as s:
            s.exec(delete(JudgeCheck))
            s.exec(delete(RunResult))
            s.exec(delete(Run))
            s.exec(delete(TestCase))
            s.commit()

    def _store_check(self, status, judge_model=JUDGE_MODEL, prompt_sha=JUDGE_PROMPT_SHA,
                     missed=()):
        with Session(engine) as s:
            s.add(JudgeCheck(
                prompt_name="stock-summary", judge_model=judge_model,
                judge_prompt_sha=prompt_sha, status=status, note="from the test",
                report={"missed": list(missed)}, n_calls=15,
            ))
            s.commit()

    @patch("app.worker.evaluate_test_case")
    def _judge_drop(self, mock_eval, scored_by_old_judge_prompt=False):
        """v2 is worse on the judge only; embedding is unchanged."""
        for version, judge in (("v1", 0.9), ("v2", 0.2)):
            mock_eval.return_value = scored(judge=judge, embedding=0.90)
            self.client.post("/runs", json={
                "prompt_name": "stock-summary", "prompt_version": version,
                "prompt_template": "{input}",
            })
            drain_queue()
            if scored_by_old_judge_prompt:
                mark_scored_by_old_judge_prompt(version)
        return self.client.get("/runs/diff", params=self.PARAMS).json()

    def test_never_checked_is_reported_and_does_not_block(self):
        body = self._judge_drop()

        self.assertEqual(body["judge_check"]["status"], "unchecked")
        self.assertEqual(body["status"], "regressed")

    def test_failed_check_sets_the_judge_aside(self):
        self._store_check("failed")

        body = self._judge_drop()

        self.assertEqual(body["judge_check"]["status"], "failed")
        self.assertEqual(body["status"], "inconclusive")
        judge = next(m for m in body["cases"][0]["metrics"] if m["metric"] == "llm_judge")
        self.assertEqual(judge["status"], "inconclusive")

    def test_partial_check_reports_blind_spots_but_still_counts(self):
        missed = [{"item_id": "b4", "defect": "claim not in the news"}]
        self._store_check("partial", missed=missed)

        body = self._judge_drop()

        self.assertEqual(body["judge_check"]["status"], "partial")
        self.assertEqual(body["judge_check"]["missed"], missed)
        self.assertEqual(body["status"], "regressed")

    def test_check_of_another_judge_or_prompt_does_not_apply(self):
        # A check describes one model AND one prompt. Either changed, it is
        # someone else's result.
        # 中文：檢驗結果只屬於「那個模型 + 那段 prompt」。
        self._store_check("failed", judge_model="some/other-judge")
        self._store_check("failed", prompt_sha="000000000000")

        body = self._judge_drop()

        self.assertEqual(body["judge_check"]["status"], "unchecked")

    def test_newest_check_wins(self):
        self._store_check("failed")
        self._store_check("validated")

        body = self._judge_drop()

        self.assertEqual(body["judge_check"]["status"], "validated")

    def test_the_check_shown_is_for_the_prompt_that_scored_the_runs(self):
        """Today's judge prompt passed its check; these runs were scored by the
        previous one, which only got a partial. Showing today's "validated"
        next to them would vouch for numbers the validated prompt never made.

        中文：現在的裁判 prompt 通過檢驗，不代表打這些分數的舊 prompt 也通過。
        """
        self._store_check("validated")
        self._store_check("partial", prompt_sha=OLD_JUDGE_PROMPT_SHA)

        body = self._judge_drop(scored_by_old_judge_prompt=True)

        self.assertEqual(body["judge_check"]["status"], "partial")
        self.assertEqual(body["judge_check"]["judge_prompt_sha"], OLD_JUDGE_PROMPT_SHA)


if __name__ == "__main__":
    unittest.main()
