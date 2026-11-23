"""Tests for the scoring primitives and the retry decorator in eval_loop_v2.

The OpenRouter client is mocked throughout: these tests never touch the network
and never spend money. What they cover is the code that turns a provider
response into a score - in particular the judge's JSON parsing, which is what
produces the None that drives the whole `inconclusive` state downstream.

中文：judge 的 JSON 解析是 inconclusive 狀態的來源，原本完全沒測到。
"""

import os

os.environ.setdefault("OPENROUTER_API_KEY", "test-key")

import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import eval_loop_v2

# The tests live in tests/, one level below the project root that holds .env
# and the importable modules.
# 中文：測試在 tests/ 底下，.env 和模組在上一層的專案根目錄。
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class FakeStatusError(Exception):
    """Shaped like an openai APIStatusError: it carries the HTTP status."""

    def __init__(self, status_code: int, message: str = "upstream said no"):
        super().__init__(message)
        self.status_code = status_code


class FakeResponseError(Exception):
    """Some clients hang the status off a nested response instead."""

    def __init__(self, status_code: int, message: str = "upstream said no"):
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status_code)


def fake_response(content, finish_reason="stop", usage=None):
    """Mimic the shape of an OpenAI-compatible chat completion response."""
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content=content),
                finish_reason=finish_reason,
            )
        ],
        usage=usage,
    )


def fake_usage(total=120, reasoning=40, cost=0.0, prompt=30, completion=90):
    return SimpleNamespace(
        total_tokens=total,
        prompt_tokens=prompt,
        completion_tokens=completion,
        completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning),
        cost=cost,
    )


class TestKeywordMatch(unittest.TestCase):
    def test_counts_the_fraction_of_keywords_present(self):
        score = eval_loop_v2.score_keyword_match("Meta 營收成長", ["Meta", "營收", "EPS"])
        self.assertAlmostEqual(score, 2 / 3)

    def test_returns_zero_when_nothing_matches(self):
        self.assertEqual(eval_loop_v2.score_keyword_match("無關內容", ["Meta"]), 0.0)

    def test_returns_one_when_everything_matches(self):
        self.assertEqual(eval_loop_v2.score_keyword_match("Meta 營收", ["Meta", "營收"]), 1.0)


class TestJudgeParsing(unittest.TestCase):
    def call_judge(self, content, finish_reason="stop"):
        with patch.object(
            eval_loop_v2.client.chat.completions, "create",
            return_value=fake_response(content, finish_reason),
        ):
            return eval_loop_v2.score_llm_judge("output", "reference", source="source")

    def test_parses_a_clean_json_response(self):
        result = self.call_judge('{"score": 0.8, "reason": "covers the key facts"}')

        self.assertEqual(result["score"], 0.8)
        self.assertEqual(result["reason"], "covers the key facts")

    def test_strips_a_markdown_code_fence(self):
        """Models wrap JSON in ```json fences constantly; unwrapped it fails to parse."""
        result = self.call_judge('```json\n{"score": 0.7, "reason": "partial"}\n```')

        self.assertEqual(result["score"], 0.7)

    def test_malformed_json_yields_none_rather_than_a_number(self):
        """A None here must never be silently turned into a 0 - a 0 is a real,
        terrible score, while None means the case was not measured at all.

        中文：None 是「沒測到」，0 是「測到了但很爛」，兩者不能混。
        """
        result = self.call_judge("I think this is about 0.8 out of 1.")

        self.assertIsNone(result["score"])
        self.assertIn("[parse failed]", result["reason"])

    def test_missing_score_key_yields_none(self):
        result = self.call_judge('{"reason": "forgot the score"}')

        self.assertIsNone(result["score"])

    def test_non_numeric_score_yields_none(self):
        result = self.call_judge('{"score": "high", "reason": "oops"}')

        self.assertIsNone(result["score"])

    def test_empty_response_content_does_not_crash(self):
        result = self.call_judge(None)

        self.assertIsNone(result["score"])

    def test_truncation_is_distinguishable_from_bad_formatting(self):
        """Both produce score=None, but the fixes are opposite: raise max_tokens
        versus rewrite the judge prompt. finish_reason is what tells them apart.

        中文：截斷和格式寫壞都是 None，靠 finish_reason 才分得出來。
        """
        truncated = self.call_judge('{"score": 0.8, "rea', finish_reason="length")
        malformed = self.call_judge("not json at all", finish_reason="stop")

        self.assertIsNone(truncated["score"])
        self.assertIsNone(malformed["score"])
        self.assertEqual(truncated["finish_reason"], "length")
        self.assertEqual(malformed["finish_reason"], "stop")

    def test_raw_response_is_kept_on_success_too(self):
        """Not just on failure - otherwise re-scoring later means re-paying for
        the API calls."""
        raw = '{"score": 0.9, "reason": "good"}'
        result = self.call_judge(raw)

        self.assertEqual(result["raw"], raw)


class TestRetryWithBackoff(unittest.TestCase):
    def test_retries_a_rate_limit_error_then_succeeds(self):
        calls = []

        @eval_loop_v2.retry_with_backoff(max_retries=5, base_delay=0)
        def flaky():
            calls.append(1)
            if len(calls) < 3:
                raise FakeStatusError(429)
            return "ok"

        with patch.object(eval_loop_v2.time, "sleep"):
            self.assertEqual(flaky(), "ok")
        self.assertEqual(len(calls), 3)

    def test_a_non_retryable_error_is_raised_immediately(self):
        """Retrying a 401 or a malformed request just wastes the quota."""
        calls = []

        @eval_loop_v2.retry_with_backoff(max_retries=5, base_delay=0)
        def broken():
            calls.append(1)
            raise FakeStatusError(401, "invalid api key")

        with patch.object(eval_loop_v2.time, "sleep"):
            with self.assertRaises(FakeStatusError):
                broken()
        self.assertEqual(len(calls), 1, "must not retry a non-rate-limit error")

    def test_gives_up_after_max_retries(self):
        calls = []

        @eval_loop_v2.retry_with_backoff(max_retries=3, base_delay=0)
        def always_limited():
            calls.append(1)
            raise FakeStatusError(429)

        with patch.object(eval_loop_v2.time, "sleep"):
            with self.assertRaises(FakeStatusError):
                always_limited()
        self.assertEqual(len(calls), 3)

    def test_backoff_delay_grows_exponentially(self):
        """Fixed-interval retries against a shared rate limit just re-collide."""
        @eval_loop_v2.retry_with_backoff(max_retries=4, base_delay=1.0)
        def always_limited():
            raise FakeStatusError(429)

        with patch.object(eval_loop_v2.time, "sleep") as sleep:
            with self.assertRaises(FakeStatusError):
                always_limited()

        delays = [call.args[0] for call in sleep.call_args_list]
        self.assertEqual(len(delays), 3)  # 4 attempts -> 3 waits
        # jitter is uniform(0, 1), so each delay sits in [2^n, 2^n + 1)
        for n, delay in enumerate(delays):
            self.assertGreaterEqual(delay, 2 ** n)
            self.assertLess(delay, 2 ** n + 1)


class TestEvalServiceMapping(unittest.TestCase):
    """app.eval_service is the layer that turns scorer output into DB columns.

    Mocking evaluate_test_case wholesale (as the API tests do) skips this
    mapping entirely, so judge_raw could quietly be dropped and every other test
    would still pass. Mutation testing is how that gap was found.

    中文：API 測試整個 mock 掉這層，所以 judge_raw 被丟掉也測不出來。
    """

    def test_judge_provenance_is_carried_into_the_returned_row(self):
        from app.eval_service import evaluate_test_case
        from app.models import TestCase

        test_case = TestCase(
            id="tc001", prompt_name="p", input="in",
            expected_keywords=["Meta"], reference_answer="ref",
        )
        judge_result = {
            "score": 0.8, "reason": "ok",
            "finish_reason": "length", "raw": '{"score": 0.8, "rea',
        }

        generated = {"output": "generated", "finish_reason": "stop"}
        with patch.object(eval_loop_v2, "run_case", return_value=generated), \
             patch.object(eval_loop_v2, "score_keyword_match", return_value=1.0), \
             patch.object(eval_loop_v2, "score_llm_judge", return_value=judge_result), \
             patch.object(eval_loop_v2, "score_embedding_similarity", return_value=0.9):
            row = evaluate_test_case(test_case, "{input}", "gen-m", "judge-m", 0.42)

        self.assertEqual(row["judge_raw"], '{"score": 0.8, "rea')
        self.assertEqual(row["judge_finish_reason"], "length")
        self.assertEqual(row["score_llm_judge"], 0.8)
        self.assertEqual(row["output"], "generated")
        self.assertEqual(row["gen_finish_reason"], "stop")

    def test_temperature_reaches_the_generation_call(self):
        from app.eval_service import evaluate_test_case
        from app.models import TestCase

        test_case = TestCase(
            id="tc001", prompt_name="p", input="in",
            expected_keywords=["Meta"], reference_answer="ref",
        )

        with patch.object(eval_loop_v2, "run_case",
                          return_value={"output": "out", "finish_reason": "stop"}) as run_case, \
             patch.object(eval_loop_v2, "score_keyword_match", return_value=1.0), \
             patch.object(eval_loop_v2, "score_llm_judge",
                          return_value={"score": 0.8, "reason": "", "finish_reason": "stop", "raw": "{}"}), \
             patch.object(eval_loop_v2, "score_embedding_similarity", return_value=0.9):
            evaluate_test_case(test_case, "{input}", "gen-m", "judge-m", 0.42)

        self.assertEqual(run_case.call_args.kwargs["temperature"], 0.42)


class TestJudgeSeesTheSource(unittest.TestCase):
    """Measured on 2026-11-05 (scripts/check_judge.py, gpt-4.1): given only the
    reference answer, the judge scored "28%" written as "18%" at 0.9, the same
    as a correct answer - the reference does not contain the number, so there
    was nothing to contradict it. The source text is what makes facts checkable.

    中文：只給參考答案時，數字寫錯也拿 0.9，因為參考答案裡根本沒有那個數字。
    """

    def sent_prompt(self, **kwargs):
        with patch.object(
            eval_loop_v2.client.chat.completions, "create",
            return_value=fake_response('{"score": 0.5, "reason": "x"}'),
        ) as create:
            eval_loop_v2.score_llm_judge("the output", "the reference", **kwargs)
        return create.call_args.kwargs["messages"][0]["content"]

    def test_the_source_text_reaches_the_judge(self):
        prompt = self.sent_prompt(source="營收年增 28%")

        self.assertIn("營收年增 28%", prompt)
        self.assertIn("the reference", prompt)
        self.assertIn("the output", prompt)

    def test_the_source_is_required(self):
        # A judge silently scoring without the source would quietly bring the
        # blind spot back, so leaving it out is an error rather than a default.
        # 中文：忘了傳原文不能默默照跑，否則盲點又悄悄回來了。
        with self.assertRaises(TypeError):
            eval_loop_v2.score_llm_judge("the output", "the reference")

    def test_evaluate_test_case_passes_the_input_as_the_source(self):
        from app.eval_service import evaluate_test_case
        from app.models import TestCase

        test_case = TestCase(
            id="tc001", prompt_name="p", input="the news article",
            expected_keywords=["Meta"], reference_answer="ref",
        )
        with patch.object(eval_loop_v2, "run_case",
                          return_value={"output": "out", "finish_reason": "stop"}), \
             patch.object(eval_loop_v2, "score_keyword_match", return_value=1.0), \
             patch.object(eval_loop_v2, "score_llm_judge",
                          return_value={"score": 0.8, "reason": "", "finish_reason": "stop",
                                        "raw": "{}"}) as judge, \
             patch.object(eval_loop_v2, "score_embedding_similarity", return_value=0.9):
            evaluate_test_case(test_case, "{input}", "gen-m", "judge-m", 0.7)

        self.assertEqual(judge.call_args.kwargs["source"], "the news article")


class TestMissingApiKey(unittest.TestCase):
    """A missing key must fail at import with instructions, not a bare KeyError.

    Run in a subprocess: the check happens at module import, so it cannot be
    exercised by reloading the module inside the test process without leaving
    eval_loop_v2 half-initialised for every later test.

    中文：這個檢查發生在 import 時，只能開子行程測，否則會把模組搞成半初始化狀態。
    """

    @unittest.skipIf(
        (PROJECT_ROOT / ".env").exists(),
        "a .env file is present, so dotenv legitimately supplies the key",
    )
    def test_import_fails_with_actionable_instructions(self):
        env = {k: v for k, v in os.environ.items() if k != "OPENROUTER_API_KEY"}
        env["PYTHONPATH"] = str(PROJECT_ROOT)

        result = subprocess.run(
            [sys.executable, "-c", "import eval_loop_v2"],
            capture_output=True, text=True, env=env,
        )

        self.assertNotEqual(result.returncode, 0)
        self.assertIn("OPENROUTER_API_KEY is not set", result.stderr)
        self.assertIn(".env", result.stderr, "must say how to fix it")
        self.assertNotIn("KeyError", result.stderr)


class TestGeneratorProviderIsPinned(unittest.TestCase):
    """The paid generator is pinned to one provider and precision, as in
    experiments/version-comparison. Without the pin, OpenRouter may route the
    same model name to a different provider or quantisation between runs - a
    change in the measuring instrument that no stored field would show.

    中文：同一個 model 名稱，OpenRouter 可能送到不同 provider 或不同精度，
    這種變化資料庫裡完全看不出來，所以要固定。
    """

    def sent(self, model):
        with patch.object(
            eval_loop_v2.client.chat.completions, "create",
            return_value=fake_response("a summary"),
        ) as create:
            eval_loop_v2.run_case({"prompt_template": "{input}", "input": "x"}, model=model)
        return create.call_args.kwargs

    def test_default_generator_is_the_paid_model(self):
        self.assertFalse(eval_loop_v2.GEN_MODEL.endswith(":free"))

    def test_default_generator_is_pinned_without_fallbacks(self):
        provider = self.sent(eval_loop_v2.GEN_MODEL)["extra_body"]["provider"]

        self.assertEqual(provider["order"], ["novita"])
        self.assertFalse(provider["allow_fallbacks"])
        self.assertEqual(provider["quantizations"], ["bf16"])

    def test_another_model_is_not_forced_onto_that_provider(self):
        # A user-chosen model Novita does not serve would fail with the pin.
        # 中文：使用者自選的模型不一定在 Novita 上，硬套會直接失敗。
        self.assertNotIn("extra_body", self.sent("some/other-model"))


class TestGeneration(unittest.TestCase):
    """run_case must survive a model that returns no content at all.

    A reasoning model can spend its entire token budget thinking and return
    content=None with finish_reason="length". This was a live crash: the real
    API returned exactly that and keyword scoring died on `kw in None`.

    中文：reasoning model 可能把額度用光、content 回 None，這是實際打 API 時遇到的 crash。
    """

    def call_run_case(self, content, finish_reason="stop"):
        with patch.object(
            eval_loop_v2.client.chat.completions, "create",
            return_value=fake_response(content, finish_reason),
        ):
            return eval_loop_v2.run_case(
                {"prompt_template": "{input}", "input": "x"}, model="m"
            )

    def test_returns_text_and_finish_reason(self):
        result = self.call_run_case("a summary")

        self.assertEqual(result["output"], "a summary")
        self.assertEqual(result["finish_reason"], "stop")

    def test_none_content_becomes_empty_string_not_a_crash(self):
        result = self.call_run_case(None, finish_reason="length")

        self.assertEqual(result["output"], "")
        self.assertEqual(result["finish_reason"], "length")

    def test_a_truncated_generation_is_still_reported_as_truncated(self):
        """Because keyword/embedding/judge will all score it terribly, and that
        must be attributable to truncation rather than to the prompt."""
        result = self.call_run_case("half a sen", finish_reason="length")

        self.assertEqual(result["finish_reason"], "length")

    def test_generation_temperature_and_token_budget_are_sent(self):
        with patch.object(
            eval_loop_v2.client.chat.completions, "create",
            return_value=fake_response("ok"),
        ) as create:
            eval_loop_v2.run_case(
                {"prompt_template": "{input}", "input": "x"}, model="m", temperature=0.42
            )

        self.assertEqual(create.call_args.kwargs["temperature"], 0.42)
        self.assertEqual(create.call_args.kwargs["max_tokens"], eval_loop_v2.GEN_MAX_TOKENS)

    def test_judge_gets_a_budget_that_fits_a_reasoning_preamble(self):
        """200 tokens truncated every candidate judge; this guards the fix."""
        self.assertGreaterEqual(eval_loop_v2.JUDGE_MAX_TOKENS, 1000)


class TestRetryDeadline(unittest.TestCase):
    """max_retries alone does not bound wall-clock time; the deadline does.

    中文：只有 max_retries 的話，最多等多久是另外兩個參數相乘的副作用，講不出數字。
    """

    def test_gives_up_when_the_next_wait_would_exceed_the_deadline(self):
        calls = []

        @eval_loop_v2.retry_with_backoff(max_retries=8, base_delay=10.0, deadline=1.0)
        def always_limited():
            calls.append(1)
            raise FakeStatusError(429)

        with patch.object(eval_loop_v2.time, "sleep") as sleep:
            with self.assertRaises(FakeStatusError):
                always_limited()

        self.assertEqual(len(calls), 1, "a 10s wait against a 1s deadline must not be taken")
        sleep.assert_not_called()

    def test_individual_waits_are_capped(self):
        """Uncapped doubling reaches absurd single waits; the pool does not care."""
        @eval_loop_v2.retry_with_backoff(
            max_retries=8, base_delay=1.0, max_delay=5.0, deadline=10_000
        )
        def always_limited():
            raise FakeStatusError(429)

        with patch.object(eval_loop_v2.time, "sleep") as sleep:
            with self.assertRaises(FakeStatusError):
                always_limited()

        delays = [c.args[0] for c in sleep.call_args_list]
        self.assertEqual(len(delays), 7)
        for delay in delays:
            self.assertLessEqual(delay, 5.0 + 1.0, "cap plus jitter")
        self.assertGreater(max(delays), 4.0, "must still have grown towards the cap")

    def test_the_default_deadline_is_sized_for_a_shared_pool(self):
        """15 seconds of patience was not enough against a shared upstream pool."""
        self.assertGreaterEqual(eval_loop_v2.RETRY_DEADLINE_SECONDS, 120)

    def test_the_deadline_is_actually_reachable(self):
        """max_retries must not run out before the deadline does.

        This shipped broken once: 8 attempts capped at 60s each can only total
        ~126s, so a 300s deadline could never be hit and the limit that was
        deliberately chosen never applied.

        中文：重試次數如果先用完，deadline 就永遠碰不到，等於沒有那個設定。
        """
        total = 0.0
        for attempt in range(eval_loop_v2.RETRY_MAX_ATTEMPTS - 1):
            total += min(2 ** attempt, eval_loop_v2.RETRY_MAX_DELAY_SECONDS)

        self.assertGreater(
            total, eval_loop_v2.RETRY_DEADLINE_SECONDS,
            "max_retries exhausts before the deadline; the deadline is dead code",
        )


class TestEmptyProviderResponse(unittest.TestCase):
    """A 200 response with no choices must fail clearly, not with a TypeError.

    Seen live: one nemotron call returned choices=None and the next identical
    call succeeded. The old code turned that into an opaque TypeError raised
    from inside keyword scoring.

    中文：provider 偶爾回 200 但沒有 choices，舊寫法會變成看不懂的 TypeError。
    """

    def _response(self, choices):
        return SimpleNamespace(choices=choices)

    def test_run_case_raises_a_named_error_when_choices_is_none(self):
        with patch.object(eval_loop_v2.client.chat.completions, "create",
                          return_value=self._response(None)):
            with self.assertRaises(eval_loop_v2.EmptyResponseError) as ctx:
                eval_loop_v2.run_case(
                    {"prompt_template": "{input}", "input": "x"}, model="some-model"
                )

        self.assertIn("some-model", str(ctx.exception))

    def test_run_case_raises_when_choices_is_empty(self):
        with patch.object(eval_loop_v2.client.chat.completions, "create",
                          return_value=self._response([])):
            with self.assertRaises(eval_loop_v2.EmptyResponseError):
                eval_loop_v2.run_case(
                    {"prompt_template": "{input}", "input": "x"}, model="m"
                )

    def test_judge_raises_the_same_named_error(self):
        with patch.object(eval_loop_v2.client.chat.completions, "create",
                          return_value=self._response(None)):
            with self.assertRaises(eval_loop_v2.EmptyResponseError):
                eval_loop_v2.score_llm_judge("out", "ref", source="src", model="m")

    def test_it_is_not_a_typeerror(self):
        """The whole point: the failure must name the cause."""
        self.assertTrue(issubclass(eval_loop_v2.EmptyResponseError, RuntimeError))
        self.assertFalse(issubclass(eval_loop_v2.EmptyResponseError, TypeError))


class TestWhatCountsAsRetryable(unittest.TestCase):
    """Decided by HTTP status, not by words in the error message.

    The old rule was `"429" in str(e) or "rate" in str(e).lower()`, wrong both
    ways: "Failed to generate completion" matches because "geneRATEd" contains
    "rate", and OpenRouter's real rate-limit message, "Provider returned error",
    matches neither pattern.

    中文：舊的字串比對，"generate" 裡有 "rate" 會被誤判；真正的 429 訊息反而沒有關鍵字。
    """

    def test_rate_limited_is_retryable(self):
        self.assertTrue(eval_loop_v2.is_retryable(FakeStatusError(429)))

    def test_a_gateway_error_is_retryable(self):
        """Seen live: a 504 whose metadata showed an upstream 429 underneath."""
        self.assertTrue(eval_loop_v2.is_retryable(FakeStatusError(504)))

    def test_server_errors_are_retryable(self):
        for status in (500, 502, 503):
            self.assertTrue(eval_loop_v2.is_retryable(FakeStatusError(status)), status)

    def test_a_bad_key_is_not_retryable(self):
        """It fails identically every time; retrying only delays the error."""
        self.assertFalse(eval_loop_v2.is_retryable(FakeStatusError(401)))

    def test_a_retired_model_is_not_retryable(self):
        self.assertFalse(eval_loop_v2.is_retryable(FakeStatusError(404)))

    def test_a_malformed_request_is_not_retryable(self):
        self.assertFalse(eval_loop_v2.is_retryable(FakeStatusError(400)))

    def test_the_word_generate_no_longer_looks_like_a_rate_limit(self):
        """The exact false positive the old substring rule produced.

        中文：這就是舊寫法的假陽性——"generate" 裡面有 "rate"。
        """
        self.assertIn("rate", "Failed to generate completion".lower())
        self.assertFalse(eval_loop_v2.is_retryable(RuntimeError("Failed to generate completion")))

    def test_a_status_on_a_nested_response_is_still_found(self):
        self.assertTrue(eval_loop_v2.is_retryable(FakeResponseError(429)))
        self.assertFalse(eval_loop_v2.is_retryable(FakeResponseError(401)))

    def test_a_request_that_never_got_an_answer_is_retryable(self):
        """No status means no reply: a dropped connection or a timeout."""
        from openai import APIConnectionError, APITimeoutError

        request = SimpleNamespace(method="POST", url="https://openrouter.ai")
        self.assertTrue(eval_loop_v2.is_retryable(APITimeoutError(request=request)))
        self.assertTrue(
            eval_loop_v2.is_retryable(APIConnectionError(request=request))
        )

    def test_an_ordinary_bug_is_not_retried(self):
        """A TypeError in our own code is not going to fix itself."""
        self.assertFalse(eval_loop_v2.is_retryable(TypeError("NoneType is not subscriptable")))


class TestUsageCapture(unittest.TestCase):
    """What a call cost has to be recorded while the response is in hand.

    中文：花了多少 token、多少錢，只有在回應還在手上時才拿得到。
    """

    def call_run_case(self, usage):
        with patch.object(
            eval_loop_v2.client.chat.completions, "create",
            return_value=fake_response("a summary", usage=usage),
        ):
            return eval_loop_v2.run_case(
                {"prompt_template": "{input}", "input": "x"}, model="m"
            )

    def test_tokens_and_cost_are_captured(self):
        result = self.call_run_case(fake_usage(total=391, reasoning=325, cost=0.0))

        self.assertEqual(result["usage"]["tokens"], 391)
        self.assertEqual(result["usage"]["reasoning_tokens"], 325)
        self.assertEqual(result["usage"]["cost"], 0.0)

    def test_free_costs_zero_and_unreported_costs_none(self):
        """0.0 means free; None means the provider did not say. Not the same.

        中文：0.0 是免費，None 是 provider 沒講，兩者不能混為一談。
        """
        free = self.call_run_case(fake_usage(cost=0.0))
        silent = self.call_run_case(None)

        self.assertEqual(free["usage"]["cost"], 0.0)
        self.assertIsNone(silent["usage"]["cost"])

    def test_a_response_without_usage_does_not_crash(self):
        result = self.call_run_case(None)

        self.assertIsNone(result["usage"]["tokens"])
        self.assertEqual(result["output"], "a summary")

    def test_reasoning_tokens_explain_a_truncation(self):
        """The real case: 325 reasoning tokens against a 300 budget, no content.

        中文：reasoning 把額度吃光，content 回 None——看這個數字才知道原因。
        """
        with patch.object(
            eval_loop_v2.client.chat.completions, "create",
            return_value=fake_response(None, finish_reason="length",
                                       usage=fake_usage(total=391, reasoning=325)),
        ):
            result = eval_loop_v2.run_case(
                {"prompt_template": "{input}", "input": "x"}, model="m"
            )

        self.assertEqual(result["output"], "")
        self.assertEqual(result["finish_reason"], "length")
        self.assertGreater(result["usage"]["reasoning_tokens"], eval_loop_v2.GEN_MAX_TOKENS - 1)


class TestOnlyOneRetryLayer(unittest.TestCase):
    """The SDK must not retry underneath our own backoff.

    Both were running: the SDK quietly retried twice, under a second apart,
    before raising. One of our attempts was therefore three requests, and five
    attempts was fifteen requests into an already saturated pool - while the
    sub-second spacing undid the exponential backoff we had carefully measured.

    中文：兩層重試會相乘，而且底下那層不到一秒的快速重試會把退避整個抵銷。
    """

    def test_the_sdk_does_not_retry(self):
        self.assertEqual(eval_loop_v2.client.max_retries, 0)


class TestTokenSplit(unittest.TestCase):
    """Input and output are priced differently, so a total is not enough.

    中文：輸入輸出價錢差快 4 倍，只有總和換算不回成本。
    """

    def call_run_case(self, usage):
        with patch.object(
            eval_loop_v2.client.chat.completions, "create",
            return_value=fake_response("a summary", usage=usage),
        ):
            return eval_loop_v2.run_case(
                {"prompt_template": "{input}", "input": "x"}, model="m"
            )

    def test_input_and_output_are_recorded_separately(self):
        usage = self.call_run_case(fake_usage(total=391, prompt=91, completion=300))["usage"]

        self.assertEqual(usage["prompt_tokens"], 91)
        self.assertEqual(usage["completion_tokens"], 300)
        self.assertEqual(usage["tokens"], 391)

    def test_a_provider_that_omits_the_split_yields_none(self):
        """Not every provider reports it, and None is not zero."""
        bare = SimpleNamespace(total_tokens=100, completion_tokens_details=None, cost=0.0)

        usage = self.call_run_case(bare)["usage"]

        self.assertEqual(usage["tokens"], 100)
        self.assertIsNone(usage["prompt_tokens"])
        self.assertIsNone(usage["completion_tokens"])


if __name__ == "__main__":
    unittest.main()
