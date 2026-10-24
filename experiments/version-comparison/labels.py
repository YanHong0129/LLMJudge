"""The four labels, how an answer is parsed into one, and the logprob scores.

Shared by run.py (which records) and analyze.py / margins.py (which report),
so a label means exactly the same thing in both places.
中文：run.py 和分析程式共用這份，確保「什麼算 refund」在兩邊定義一致。
"""

import math
import re
from dataclasses import dataclass

LABELS = ("refund", "technical", "billing", "other")

# ---------------------------------------------------------------------------
# Parsing a whole answer (decision 4)
# ---------------------------------------------------------------------------
# Only trailing punctuation is trimmed. Quotes, markdown or a leading "Answer:"
# are format violations, and strict parsing is where those get counted.
# 中文：只去掉句尾標點。引號、markdown、"Answer:" 前綴都算沒照格式。
_TRAILING_PUNCTUATION = ".!?,;:。！"
_LABEL_WORD = re.compile(r"\b(" + "|".join(LABELS) + r")\b")


def parse_strict(raw):
    """The label if the whole answer is exactly one label, else None."""
    if raw is None:
        return None
    cleaned = raw.strip().lower().rstrip(_TRAILING_PUNCTUATION).strip()
    return cleaned if cleaned in LABELS else None


def parse_lenient(raw):
    """The label if the answer names exactly one distinct label anywhere.

    Reported next to the strict number so a reader can tell "wrong category"
    from "right category, wrong format".
    中文：跟嚴格數字並列，讓人分得出「分錯類」和「分對但格式不對」。
    """
    if raw is None:
        return None
    found = set(_LABEL_WORD.findall(raw.lower()))
    return found.pop() if len(found) == 1 else None


# ---------------------------------------------------------------------------
# Logprob scores
# ---------------------------------------------------------------------------
EXACT = "exact"
AT_LEAST = "at least"   # the true value is this or higher
AT_MOST = "at most"     # the true value is this or lower


@dataclass(frozen=True)
class Bounded:
    """A score that is either exact or only known from one side."""
    value: float
    bound: str


# The first name this had; kept so older notes and code still read correctly.
Margin = Bounded


# ---------------------------------------------------------------------------
# Per-row check: do the logprobs describe the answer that came back?
# ---------------------------------------------------------------------------
LP_OK = "ok"
LP_MISSING = "missing"     # the provider returned no logprobs for this call
LP_MISMATCH = "mismatch"   # it returned logprobs, but for a different first token


def logprobs_status(first, raw_output):
    """Check one call before trusting its logprobs.

    The pilot on 2026-10-23 found case t06 with no logprobs in 3 of 4 calls,
    and once with logprobs whose first token was '<turn|>' while the answer was
    'technical'. Scores from such a row would describe some other text, so the
    row is excluded and counted rather than scored.
    中文：小試驗發現 logprobs 可能缺漏，或描述的不是實際輸出的那段文字。
    這種資料算出來的分數沒有意義，所以排除並計數。
    """
    if not first or not first.get("top"):
        return LP_MISSING
    token = (first.get("token") or "").strip().lower()
    answer = (raw_output or "").strip().lower()
    if not token or not answer.startswith(token):
        return LP_MISMATCH
    return LP_OK


def _logsumexp(values):
    top = max(values)
    return top + math.log(sum(math.exp(v - top) for v in values))


def label_logprobs(top):
    """First-token top list [[token, logprob], ...] -> ({label: logprob}, floor).

    Tokens that the strict parser would read as the same label - 'refund',
    ' refund', 'Refund' - are one answer, so their probabilities are added
    (in log space: logsumexp). A token that is only part of a label, like
    'ref', is not counted: it is not an answer on its own.

    floor is the lowest logprob in the list. A label missing from the list is
    known only to be at or below it.
    中文：同一個標籤的不同寫法機率要加總。沒進前 20 名的標籤，只知道它
    「不高於第 20 名」。
    """
    if not top:
        return {}, None
    grouped = {}
    for token, lp in top:
        label = parse_strict(token)
        if label is not None:
            grouped.setdefault(label, []).append(lp)
    return ({label: _logsumexp(lps) for label, lps in grouped.items()},
            min(lp for _, lp in top))


# The smallest probability the API can express next to a near-certain answer.
# Logprobs arrive as float32-sized steps: every value seen in the pilot is a
# whole multiple of 2^-23 (about 1.2e-7), e.g. -8.34e-07 = 7 steps. When the
# gold label's logprob is exactly 0, all that is known is that the rest is
# smaller than about half a step, 2^-24.
# 中文：API 回傳的 logprob 是一格一格的（約 1.2e-7 一格）。剛好等於 0 時，
# 只能說「錯的機率小於半格」。
P_WRONG_RESOLUTION = 2 ** -24


def p_wrong(label_lps, gold, floor):
    """log10 P(the first token is anything other than the gold label).

    The primary score of the logprob run. It needs only the gold label's own
    probability, so unlike the margin it does not depend on a wrong label
    making the top 20. Everything that is not the gold label counts as wrong -
    another label, or a token that would fail to parse.

    Because the reported logprobs are the model's raw distribution (checked:
    they do not change with temperature), this is the chance of a wrong first
    token at temperature 1. At 0.7 the real chance is smaller.

    -6.1 means about 1 in 1.3 million. Lower is better.
    中文：主分數。只需要正確答案自己的機率，不需要錯誤標籤進前 20 名。
    -6.1 表示大約 130 萬分之 1。越低越好。
    """
    if floor is None:
        return None
    gold_lp = label_lps.get(gold)
    if gold_lp is None:
        # Gold is at or below the floor, so everything else is at least 1 - e^floor.
        return Bounded(math.log10(-math.expm1(floor)), AT_LEAST)
    if gold_lp >= 0.0:
        # Rounded to certainty (a sum of rounded values can even land above 0).
        return Bounded(math.log10(P_WRONG_RESOLUTION), AT_MOST)
    return Bounded(math.log10(-math.expm1(gold_lp)), EXACT)


def margin(label_lps, gold, floor):
    """Secondary score: log P(gold) - log P(strongest wrong label), in nats.

    Positive means the right answer leads; 17 means it is e^17 (about 24
    million) times more likely than the best wrong label.
    中文：正數代表正確答案領先。17 表示正確答案的機率是最強錯誤答案的 e^17 倍。
    """
    if floor is None:
        return None
    gold_lp = label_lps.get(gold)
    wrong = [lp for label, lp in label_lps.items() if label != gold]
    if gold_lp is not None and wrong:
        return Bounded(gold_lp - max(wrong), EXACT)
    if gold_lp is not None:
        # Every wrong label is at or below the floor.
        return Bounded(gold_lp - floor, AT_LEAST)
    if wrong:
        # The gold label is at or below the floor.
        return Bounded(floor - max(wrong), AT_MOST)
    return None
