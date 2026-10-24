"""Tests for stage 2: writing replies, judging them, and the report numbers.

All offline. The judge itself is only exercised by the pilot and the judge
check, for the same reason as run 1: a mock of the judge would test the mock.
中文：全部離線。真正的裁判交給小試驗和已知好壞的檢查。

Run:  python3 -m unittest test_stage2   (from this directory)
"""

import math
import unittest

import stage2
import stage2_analyze as sa


class RequestTextTest(unittest.TestCase):
    """What the judge is told the customer wants: the gold label plus the
    English half of the case's `why`."""

    def test_uses_label_and_english_reason_only(self):
        case = {"label": "refund",
                "why": "Asks for the $89 to be returned. 中文：要求退回 $89。"}
        self.assertEqual(stage2.request_text(case),
                         "Category: refund. Asks for the $89 to be returned.")


class ParseJudgeTest(unittest.TestCase):
    def test_plain_json(self):
        self.assertEqual(stage2.parse_judge('{"reasoning": "fine", "score": 4}'),
                         (4, "fine", stage2.JUDGE_OK))

    def test_code_fence_is_tolerated(self):
        raw = '```json\n{"reasoning": "ok", "score": 5}\n```'
        self.assertEqual(stage2.parse_judge(raw)[0], 5)

    def test_not_json(self):
        self.assertEqual(stage2.parse_judge("Score: 4")[2], stage2.JUDGE_NOT_JSON)
        self.assertEqual(stage2.parse_judge(None)[2], stage2.JUDGE_NOT_JSON)

    def test_score_outside_scale_or_not_whole_is_rejected(self):
        # A 0, a 6 or a 4.5 is not on the scale; recorded as a failure, never
        # rounded or clipped into a score the judge did not give.
        # 中文：不在 1–5 整數範圍內的分數記為失敗，不幫裁判四捨五入。
        for raw in ('{"score": 0}', '{"score": 6}', '{"score": 4.5}', '{"score": "4"}',
                    '{"reasoning": "x"}'):
            self.assertEqual(stage2.parse_judge(raw)[2], stage2.JUDGE_BAD_SCORE, raw)

    def test_bool_is_not_a_score(self):
        # In Python True == 1, so this has to be checked explicitly.
        self.assertEqual(stage2.parse_judge('{"score": true}')[2], stage2.JUDGE_BAD_SCORE)


class WordCountTest(unittest.TestCase):
    def test_counts(self):
        self.assertEqual(stage2.word_count("Hi Dana,\n\nThanks - done."), 4)
        self.assertEqual(stage2.word_count(None), 0)


class JudgeOrderTest(unittest.TestCase):
    KEYS = [("v1", "a", 1), ("v2", "a", 1), ("v1", "b", 1)]

    def test_every_reply_judged_every_round_and_rounds_in_order(self):
        order = stage2.judge_order(self.KEYS, judge_repeats=3, seed=1)
        self.assertEqual(len(order), 9)
        self.assertEqual(len(set(order)), 9)
        self.assertEqual([k[3] for k in order], sorted(k[3] for k in order))

    def test_reproducible(self):
        self.assertEqual(stage2.judge_order(self.KEYS, 3, 7), stage2.judge_order(self.KEYS, 3, 7))


class JudgedKeysTest(unittest.TestCase):
    def test_answered_judgments_count_as_done_even_if_unparseable(self):
        # The judge answered; its answer just was not a valid score. Calling
        # again would replace a recorded failure with a fresh draw.
        # 中文：裁判回答了，只是格式不對。重打一次等於把失敗換成新的抽樣。
        rows = [
            {"version": "v1", "case_id": "a", "repeat": 1, "judge_repeat": 1,
             "status": "ok", "parse_status": stage2.JUDGE_NOT_JSON},
            {"version": "v1", "case_id": "a", "repeat": 1, "judge_repeat": 2,
             "status": "api_error"},
        ]
        self.assertEqual(stage2.judged_keys(rows), {("v1", "a", 1, 1)})


class ReplyFieldsTest(unittest.TestCase):
    def test_classification_fields_are_dropped(self):
        payload = {"id": "g", "model": "m", "provider": "Novita",
                   "choices": [{"message": {"content": "Hi Dana, thanks."},
                                "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 10, "completion_tokens": 4}}
        row = stage2.reply_fields(payload)
        self.assertEqual(row["raw_output"], "Hi Dana, thanks.")
        self.assertEqual(row["words"], 3)
        self.assertNotIn("label_strict", row)
        self.assertNotIn("first_token_logprobs", row)


class CheckVerdictTest(unittest.TestCase):
    def test_median_inside_or_outside_the_expected_range(self):
        item = {"expected_min": 1, "expected_max": 2}
        self.assertEqual(sa.check_verdict(item, [1, 2, 1]), sa.CHECK_PASS)
        self.assertEqual(sa.check_verdict(item, [2, 3, 2]), sa.CHECK_PASS)
        self.assertEqual(sa.check_verdict(item, [3, 4, 3]), sa.CHECK_FAIL)
        self.assertEqual(sa.check_verdict(item, []), sa.CHECK_NO_SCORE)


class PearsonTest(unittest.TestCase):
    def test_known_values(self):
        self.assertAlmostEqual(sa.pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(sa.pearson([1, 2, 3], [3, 2, 1]), -1.0)

    def test_undefined_when_one_side_is_constant(self):
        # All replies scoring 5 is exactly the ceiling case; r is undefined.
        self.assertIsNone(sa.pearson([1, 2, 3], [5, 5, 5]))
        self.assertIsNone(sa.pearson([1], [5]))


class ReplyScoreTest(unittest.TestCase):
    def test_median_of_the_judge_repeats(self):
        self.assertEqual(sa.reply_score([4, 5, 4]), 4)
        self.assertIsNone(sa.reply_score([]))

    def test_judge_spread(self):
        self.assertEqual(sa.judge_spread([3, 5, 4]), 2)
        self.assertIsNone(sa.judge_spread([4]))


class CaseCompareTest(unittest.TestCase):
    """Per case: v2's median reply score against v1's, judged against the
    larger spread between a version's 5 replies (the same rule as before)."""

    def test_states(self):
        self.assertEqual(sa.compare_case([3, 3, 3, 3, 3], [5, 5, 5, 4, 5]), sa.V2_BETTER)
        self.assertEqual(sa.compare_case([3, 4, 3, 3, 3], [4, 4, 4, 4, 4]), sa.WITHIN_NOISE)
        self.assertEqual(sa.compare_case([5, 5, 5, 5, 5], [2, 2, 2, 2, 2]), sa.V2_WORSE)
        self.assertEqual(sa.compare_case([], [5]), sa.UNDETERMINED)



# ---------------------------------------------------------------------------
# Pairwise judging
# ---------------------------------------------------------------------------
class ParsePairTest(unittest.TestCase):
    def test_choice(self):
        self.assertEqual(stage2.parse_pair('{"reasoning": "x", "better": "B"}'),
                         ("B", "x", stage2.JUDGE_OK))
        self.assertEqual(stage2.parse_pair('{"better": "a"}')[0], "A")

    def test_anything_else_is_a_failure(self):
        for raw in ('{"better": "tie"}', '{"better": "both"}', '{"reasoning": "x"}', "A", None):
            self.assertIsNone(stage2.parse_pair(raw)[0], raw)


class PairOrderTest(unittest.TestCase):
    def test_both_orders_for_every_pair(self):
        order = stage2.pair_order([("a", 1), ("b", 1)], seed=3)
        self.assertEqual(sorted(order), [("a", 1, stage2.V1_FIRST), ("a", 1, stage2.V2_FIRST),
                                         ("b", 1, stage2.V1_FIRST), ("b", 1, stage2.V2_FIRST)])

    def test_reproducible(self):
        pairs = [("a", 1), ("b", 1), ("c", 2)]
        self.assertEqual(stage2.pair_order(pairs, 5), stage2.pair_order(pairs, 5))


class PairOutcomeTest(unittest.TestCase):
    """Two orders of one pair combine into one outcome. Picking the same reply
    both times is a win; following the position is a tie."""

    def test_same_reply_both_times_is_a_win(self):
        # v1 first: B is v2. v2 first: A is v2. Both pick v2.
        self.assertEqual(sa.pair_outcome("B", "A"), sa.V2_WINS)
        self.assertEqual(sa.pair_outcome("A", "B"), sa.V1_WINS)

    def test_following_the_position_is_a_tie(self):
        self.assertEqual(sa.pair_outcome("A", "A"), sa.TIE)
        self.assertEqual(sa.pair_outcome("B", "B"), sa.TIE)

    def test_missing_order_is_incomplete(self):
        self.assertEqual(sa.pair_outcome("A", None), sa.INCOMPLETE_PAIR)


class BodyTest(unittest.TestCase):
    SIDE = {"model": "m", "max_tokens": 200, "provider": {"order": ["x"]}}

    def test_temperature_is_sent_when_set_including_zero(self):
        params, body = stage2._body(dict(self.SIDE, temperature=0), "hi")
        self.assertEqual(params["temperature"], 0)
        self.assertEqual(body["messages"], [{"role": "user", "content": "hi"}])

    def test_null_temperature_is_left_out(self):
        params, body = stage2._body(dict(self.SIDE, temperature=None), "hi")
        self.assertNotIn("temperature", params)
        self.assertNotIn("temperature", body)


class CheckFolderTest(unittest.TestCase):
    def test_each_check_file_gets_its_own_folder(self):
        # The first check keeps the folder it was recorded in.
        self.assertEqual(stage2.check_folder("judge_check.jsonl"), stage2.CHECK_FOLDER)
        self.assertEqual(stage2.check_folder("judge_check_plausible.jsonl"),
                         "judge-check-plausible")


class WilsonTest(unittest.TestCase):
    def test_known_interval(self):
        lo, hi = sa.wilson(8, 10)
        self.assertAlmostEqual(lo, 0.490, places=3)
        self.assertAlmostEqual(hi, 0.943, places=3)

    def test_no_trials(self):
        self.assertEqual(sa.wilson(0, 0), (None, None))



class CommitmentTagTest(unittest.TestCase):
    """A heuristic tag, not a judgment: does a reply say the work is already
    done, or commit to a time? Used only to describe who wins the pairs."""

    def test_claims_of_work_already_done(self):
        for text in ("I have processed a full refund of $12 for this month.",
                     "I've already reissued your invoice.",
                     "Your refund has been processed.",
                     "The bug has been fixed in the latest version."):
            self.assertTrue(sa.commits(text), text)

    def test_time_commitments(self):
        for text in ("You should see the funds within 3-5 business days.",
                     "It will arrive within 24 hours.",
                     "The update will be out by Friday."):
            self.assertTrue(sa.commits(text), text)

    def test_passing_on_or_checking_is_not_a_commitment(self):
        for text in ("I have passed this request to our billing department for review.",
                     "I will check with the team and get back to you.",
                     "A member of our team will contact you shortly.",
                     "We will look into this as soon as possible."):
            self.assertFalse(sa.commits(text), text)


if __name__ == "__main__":
    unittest.main()
