"""Tests for run.py - the parts that decide what gets recorded.

No network: every test here runs offline. The API call itself is only checked
by the pilot run, because a mock of OpenRouter would only test the mock.
中文：這裡全部離線。真正的 API 呼叫交給小試驗驗證，mock 只會測到 mock 自己。

Run:  python3 -m unittest test_run   (from this directory)
"""

import io
import json
import unittest
import urllib.error

import run


class StrictParseTest(unittest.TestCase):
    """Decision 4: strict = exactly one label after trimming whitespace, case
    and trailing punctuation. Anything else is a parse failure, never a guess."""

    def test_accepts_exact_label(self):
        self.assertEqual(run.parse_strict("refund"), "refund")

    def test_ignores_whitespace_case_and_trailing_punctuation(self):
        self.assertEqual(run.parse_strict("  Technical.\n"), "technical")
        self.assertEqual(run.parse_strict("BILLING!"), "billing")

    def test_rejects_a_sentence_containing_a_label(self):
        # The model answered, and the answer is even right - but it did not
        # follow the format, and strict parsing must not paper over that.
        # 中文：答案可能是對的，但沒照格式。嚴格解析不能替它圓。
        self.assertIsNone(run.parse_strict("The category is refund."))

    def test_rejects_unknown_word_and_empty_output(self):
        self.assertIsNone(run.parse_strict("complaint"))
        self.assertIsNone(run.parse_strict(""))
        self.assertIsNone(run.parse_strict(None))


class LenientParseTest(unittest.TestCase):
    """The second number: find label words anywhere. Only an answer naming
    exactly one distinct label counts; naming two is still a failure."""

    def test_finds_a_single_label_inside_a_sentence(self):
        self.assertEqual(run.parse_lenient("The category is refund."), "refund")

    def test_two_different_labels_is_a_failure(self):
        self.assertIsNone(run.parse_lenient("Either billing or refund."))

    def test_the_same_label_twice_is_fine(self):
        self.assertEqual(run.parse_lenient("Refund. Definitely refund."), "refund")

    def test_does_not_match_inside_other_words(self):
        # "otherwise" contains "other"; it must not count as the label.
        self.assertIsNone(run.parse_lenient("otherwise unclear"))


class CallOrderTest(unittest.TestCase):
    """Decision 6: each repeat interleaves every (version, case) in a shuffled
    order, and the shuffle is reproducible from the seed."""

    CASES = [{"id": "a"}, {"id": "b"}, {"id": "c"}]

    def test_every_combination_appears_exactly_once_per_repeat(self):
        order = run.call_order(["v1", "v2"], self.CASES, repeats=2, seed=1)
        self.assertEqual(len(order), 2 * 3 * 2)
        self.assertEqual(len(set(order)), len(order))
        for repeat in (1, 2):
            in_repeat = [k for k in order if k[2] == repeat]
            self.assertEqual(len(in_repeat), 6)

    def test_repeats_run_in_order(self):
        # Repeat 1 finishes before repeat 2 starts, so a run stopped halfway
        # still has whole repeats, not a scatter of calls.
        order = run.call_order(["v1", "v2"], self.CASES, repeats=3, seed=1)
        self.assertEqual([k[2] for k in order], sorted(k[2] for k in order))

    def test_same_seed_same_order_different_seed_different_order(self):
        a = run.call_order(["v1", "v2"], self.CASES, repeats=2, seed=7)
        b = run.call_order(["v1", "v2"], self.CASES, repeats=2, seed=7)
        c = run.call_order(["v1", "v2"], self.CASES, repeats=2, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


class RetryableTest(unittest.TestCase):
    """Same policy as app.evaluator.is_retryable: decide by status code."""

    def _http_error(self, code):
        return urllib.error.HTTPError("u", code, "msg", {}, io.BytesIO(b""))

    def test_rate_limit_and_server_errors_are_retried(self):
        for code in (408, 409, 429, 500, 502, 503, 504):
            self.assertTrue(run.is_retryable(self._http_error(code)), code)

    def test_client_errors_are_not_retried(self):
        # A bad key or a model/provider that cannot serve the request fails
        # the same way every time; retrying only delays the error.
        for code in (400, 401, 402, 403, 404):
            self.assertFalse(run.is_retryable(self._http_error(code)), code)

    def test_connection_failures_are_retried(self):
        self.assertTrue(run.is_retryable(urllib.error.URLError("reset")))
        self.assertTrue(run.is_retryable(TimeoutError()))


class ResumeTest(unittest.TestCase):
    """A rerun skips calls that already got an answer, and retries the ones
    that only got an API error - those rows stay in the file as evidence."""

    def test_done_keys_are_answered_calls_only(self):
        rows = [
            {"version": "v1", "case_id": "a", "repeat": 1, "status": "ok"},
            {"version": "v1", "case_id": "b", "repeat": 1, "status": "api_error"},
            {"version": "v2", "case_id": "a", "repeat": 1, "status": "ok"},
        ]
        self.assertEqual(run.done_keys(rows), {("v1", "a", 1), ("v2", "a", 1)})


class RecordTest(unittest.TestCase):
    """What one API response turns into. A parse failure is a recorded row,
    not a dropped one."""

    RESPONSE = {
        "id": "gen-1",
        "model": "google/gemma-4-31b-it",
        "provider": "Novita",
        "choices": [{"message": {"content": "The answer is refund"},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 4,
                  "total_tokens": 124, "cost": 0.0000184,
                  "completion_tokens_details": {"reasoning_tokens": 0}},
    }

    def test_parse_failure_is_kept_with_raw_output(self):
        row = run.response_fields(self.RESPONSE)
        self.assertEqual(row["raw_output"], "The answer is refund")
        self.assertIsNone(row["label_strict"])
        self.assertEqual(row["label_lenient"], "refund")
        self.assertEqual(row["finish_reason"], "stop")
        self.assertEqual(row["served_provider"], "Novita")
        self.assertEqual(row["usage"]["prompt_tokens"], 120)
        self.assertEqual(row["usage"]["cost"], 0.0000184)

    def test_response_without_choices_is_recorded_not_crashed(self):
        row = run.response_fields({"id": "gen-2", "choices": None})
        self.assertIsNone(row["raw_output"])
        self.assertIsNone(row["label_strict"])
        self.assertIsNone(row["usage"]["cost"])
        self.assertIsNone(row["first_token_logprobs"])

    def test_first_token_logprobs_are_kept(self):
        payload = dict(self.RESPONSE, choices=[{
            "message": {"content": "refund"}, "finish_reason": "stop",
            "logprobs": {"content": [
                {"token": "refund", "logprob": -0.0,
                 "top_logprobs": [{"token": "refund", "logprob": -0.0},
                                  {"token": "technical", "logprob": -17.06}]},
                {"token": "<end>", "logprob": -0.1, "top_logprobs": []},
            ]},
        }])
        lp = run.response_fields(payload)["first_token_logprobs"]
        self.assertEqual(lp["token"], "refund")
        self.assertEqual(lp["top"], [["refund", -0.0], ["technical", -17.06]])

    def test_no_logprobs_requested_means_none_recorded(self):
        self.assertIsNone(run.response_fields(self.RESPONSE)["first_token_logprobs"])


class LoadCasesTest(unittest.TestCase):
    def test_default_is_the_original_set(self):
        cases, _ = run.load_cases()
        self.assertEqual(cases[0]["id"], "r01")

    def test_named_file_is_read_and_hashed_separately(self):
        hard, hard_sha = run.load_cases("cases-hard.jsonl")
        _, orig_sha = run.load_cases("cases.jsonl")
        self.assertTrue(all(c["id"].startswith("h") for c in hard))
        self.assertNotEqual(hard_sha, orig_sha)


class RunFolderTest(unittest.TestCase):
    def test_default_folder_is_unchanged_for_the_first_experiment(self):
        self.assertEqual(run.run_folder({}, "full"), run.HERE / "results" / "full")

    def test_config_folder_and_temperature_override(self):
        cfg = {"results_dir": "results/logprobs"}
        self.assertEqual(run.run_folder(cfg, "pilot", 1.0),
                         run.HERE / "results" / "logprobs" / "pilot-t1.0")


class ConfigGuardTest(unittest.TestCase):
    """Resuming into a results folder made with different settings would mix
    two experiments into one table, so it is refused."""

    def test_same_config_is_accepted(self):
        snap = {"config": {"temperature": 0.7}, "prompts": {"v1": "x"}}
        run.check_same_setup(snap, json.loads(json.dumps(snap)))

    def test_changed_setting_is_refused(self):
        old = {"config": {"temperature": 0.7}, "prompts": {"v1": "x"}}
        new = {"config": {"temperature": 0.0}, "prompts": {"v1": "x"}}
        with self.assertRaises(SystemExit):
            run.check_same_setup(old, new)


if __name__ == "__main__":
    unittest.main()
