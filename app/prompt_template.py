"""Validation for user-written prompt templates.

A template is filled in with `template.format(input=...)`, and two things go
wrong there in ways nobody notices:

- A template with no `{input}` formats to itself. The model is asked to
  summarise a news article it was never given, invents one, and the scores are
  computed on the invention. Nothing raises. **Silent.**
- Any other placeholder raises KeyError from inside the worker, which at least
  fails loudly, but fails after the run has been queued.

中文：沒有 {input} 的模板會安靜地通過——模型收不到新聞內容，卻照樣被打分。
"""

from string import Formatter
from typing import Optional

REQUIRED_FIELD = "input"


def template_problem(template: str) -> Optional[str]:
    """Return why this template cannot be used, or None if it is fine."""
    if not template.strip():
        return "The prompt is empty."

    try:
        fields = {
            name for _, name, _, _ in Formatter().parse(template) if name is not None
        }
    except ValueError as exc:
        return f"The prompt has unbalanced braces: {exc}"

    if REQUIRED_FIELD not in fields:
        return (
            "The prompt must contain {input}, which is where each test case's "
            "text is inserted. Without it the model is asked to summarise "
            "something it was never given, and the scores would be measuring an "
            "invented answer."
        )

    unknown = sorted(fields - {REQUIRED_FIELD})
    if unknown:
        listed = ", ".join("{" + name + "}" for name in unknown)
        return (
            f"Only {{input}} is filled in, but the prompt also uses {listed}. "
            "Write braces as {{ and }} if you meant them literally."
        )

    return None
