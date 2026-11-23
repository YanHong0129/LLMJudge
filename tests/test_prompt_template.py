"""Tests for prompt template validation.

中文：模板驗證。最重要的是「忘記寫 {input}」那條——它是無聲的。
"""

import unittest

from app.prompt_template import template_problem


class TestAcceptedTemplates(unittest.TestCase):
    def test_a_template_with_input_is_fine(self):
        self.assertIsNone(template_problem("用一句話總結這篇股票新聞：{input}"))

    def test_input_may_appear_more_than_once(self):
        self.assertIsNone(template_problem("{input}\n\nSummarise: {input}"))

    def test_escaped_braces_are_allowed(self):
        """A prompt asking for JSON needs literal braces."""
        self.assertIsNone(template_problem('Return {{"summary": "..."}} for {input}'))


class TestRejectedTemplates(unittest.TestCase):
    def test_a_template_without_input_is_rejected(self):
        """The dangerous one: it formats to itself and nothing raises.

        The model is asked to summarise an article it was never given, invents
        one, and the scores measure the invention.

        中文：這條是無聲的——模型收不到內容卻照樣被打分。
        """
        problem = template_problem("用一句話總結這篇股票新聞")

        self.assertIsNotNone(problem)
        self.assertIn("{input}", problem)

    def test_an_unknown_placeholder_is_rejected(self):
        problem = template_problem("總結 {news}：{input}")

        self.assertIsNotNone(problem)
        self.assertIn("{news}", problem)

    def test_unbalanced_braces_are_rejected(self):
        self.assertIsNotNone(template_problem("總結 {input"))

    def test_an_empty_prompt_is_rejected(self):
        self.assertIsNotNone(template_problem("   "))

    def test_the_message_says_what_to_do(self):
        """An error that only says 'invalid' leaves the writer guessing."""
        problem = template_problem("總結這篇新聞")

        self.assertIn("test case", problem)


if __name__ == "__main__":
    unittest.main()
