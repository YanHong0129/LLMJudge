"""
app/evaluator.py - provider calls (via OpenRouter) and the three scorers.

Why it looks the way it does:

1. It calls OpenRouter (an OpenAI-compatible interface) rather than one
   vendor's API, so a single key reaches free models from several vendors - which
   is what makes "compare across models", the point of this project, practical.
2. The generation model and the judge model are deliberately different, to avoid
   self-preference bias: a model that both produces and grades an answer tends
   to favour its own output.
3. Exponential backoff was added. Free models are rate-limited tightly (usually
   20 req/min); without retries you get rejected after three or four cases.

WARNING: free model IDs rotate regularly. Before running, check that the two IDs
below are still alive at https://openrouter.ai/models?max_price=0. If one is
gone, swap in any model ending in :free - no logic needs to change.
中文：免費模型 ID 會常態性輪替，跑之前先確認下面兩個 id 還活著。
"""

import os
import hashlib
import json
import re
import time
import random
from functools import wraps
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import APIConnectionError, APITimeoutError, OpenAI
from sentence_transformers import SentenceTransformer, util

# python-dotenv was already a dependency but nothing ever called this, so a .env
# file was silently ignored. It is a no-op when .env is absent, and it never
# overrides a variable that is already exported.
# The path is explicit: bare load_dotenv() locates .env by walking the call
# stack, which makes it depend on how the process was started.
# 中文：明確指定路徑。不帶參數的 load_dotenv 靠 call stack 找檔案，會隨啟動方式而變。
# This file sits in app/, so .env is one level up, at the project root.
load_dotenv(Path(__file__).resolve().parent.parent / ".env")

# Checked at import rather than at call time, so a missing key fails when the
# process starts instead of halfway through a run that has already spent quota.
# 中文：在 import 時就檢查，避免跑到一半才發現沒 key、白花額度。
API_KEY = os.environ.get("OPENROUTER_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "OPENROUTER_API_KEY is not set.\n"
        "  cp .env.example .env   and put your key in it, or\n"
        "  export OPENROUTER_API_KEY=sk-or-...\n"
        "Get a key at https://openrouter.ai/keys . Tests do not need a real key."
    )

# max_retries=0 turns the SDK's own retrying off, leaving retry_with_backoff as
# the only layer. They were both running: the SDK quietly retried twice, under a
# second apart, before raising - so one of our attempts was three requests, and
# five attempts was fifteen requests into an already saturated pool. Sub-second
# retries are also the worst possible response to a 429.
# 中文：SDK 預設會自己偷偷重試 2 次、間隔不到一秒。兩層重試會相乘，
# 而且底下那層的快速重試會把上面精心設計的退避整個抵銷掉。
client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=API_KEY,
    max_retries=0,
)

embed_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

# Paid since 2026-11-05: the same model as the old ":free" id, but served
# reliably. The free pool failed 7 of 17 runs (see LESSONS.md lesson 1),
# and a noise floor needs 5 runs per version that finish. The paid tier costs
# under $0.001 per run here.
# 中文：同一個模型的付費版。免費池 17 次 run 掛了 7 次，量噪音需要每版 5 次都跑完。
GEN_MODEL = "google/gemma-4-31b-it"
# Pinned for the default generator only. Without it OpenRouter may serve the
# same model name from another provider or quantisation between runs, a change
# no stored field would show. Not stored on the Run row: if this pin ever
# changes, treat it like a model change and re-measure the noise floor.
# 中文：不固定的話，同一個名字可能被送到不同 provider 或精度，資料庫看不出來。
# 這個設定沒存進 Run；改了它就要當成換模型，重量噪音。
GEN_PROVIDERS = {
    GEN_MODEL: {"order": ["novita"], "allow_fallbacks": False, "quantizations": ["bf16"]},
}
# Deliberately a different vendor from the generator (self-preference bias).
# Paid rather than free since 2026-11-05: the previous free judge,
# nex-agi/nex-n2.5-pro:free, was delisted, which made every judge score fail.
# gpt-4.1 is the judge that did best on known-good/known-bad answers in
# experiments/version-comparison; that result does not transfer to THIS
# prompt, which is why scripts/check_judge.py exists.
# 中文：原本的免費裁判被下架，所有裁判分數都失敗。gpt-4.1 是實驗裡表現最好的，
# 但那個結果不能直接套到這段 prompt 上，所以要另外跑 check_judge.py 驗證。
JUDGE_MODEL = "openai/gpt-4.1"

# Token budgets are named constants because they are a failure mode, not a knob.
# Most current free models emit a reasoning preamble that is billed against
# max_tokens before any visible content appears. The original judge budget of 200
# was sized for models that did not do this: every candidate judge came back
# truncated (finish_reason="length") with an empty or half-written JSON object.
# 中文：現在的免費模型多半會先吐 reasoning，那些 token 也算在 max_tokens 裡。
# 原本 judge 只給 200，所有候選 judge 都被截斷，根本不是 prompt 的問題。
GEN_MAX_TOKENS = 300
JUDGE_MAX_TOKENS = 1200

# Generation temperature is pinned explicitly rather than inherited from the
# provider default. It is both the main source of score noise and a confounding
# variable for prompt-version comparison: on a provider default, OpenRouter
# swapping its backend or changing that default would silently invalidate any
# measured noise floor, with no way to detect it after the fact.
# 0.7 rather than 0 because 0 cannot detect a prompt that is fragile at
# temperature - and that fragility is part of prompt quality.
# 中文：不吃 provider 預設，否則 baseline 會靜默失效且事後查不出來。
GEN_TEMPERATURE = 0.7


# ---------------------------------------------------------------------------
# 0. Retry with exponential backoff
#    A prototype of how the future job scheduler will handle external API
#    failures, worked out at the smallest possible scale: catch the statuses
#    worth retrying -> back off exponentially in the attempt count ->
#    add random jitter so concurrent requests do not all retry in lockstep.
# ---------------------------------------------------------------------------
# How long to keep trying a single call before giving up, in seconds.
# Sized for the failure that actually happens: the free tier's limit is not
# per-key, it is a pool shared with every other free user
# (limit_source: upstream_provider_shared_pool). That pool frees up on its own
# schedule, so patience is the only lever that works - there is nothing to
# negotiate and no quota of ours to conserve.
# 中文：免費額度的限制不是綁在你的 key 上，是所有免費用戶共用一個池子。
# 池子什麼時候空出來不是你能控制的，所以唯一有用的手段就是等久一點。
RETRY_DEADLINE_SECONDS = 300.0
RETRY_MAX_DELAY_SECONDS = 60.0

# Which HTTP statuses are worth trying again.
#
#   429  rate limited
#   408  the request timed out
#   409  a transient conflict upstream
#   5xx  the provider failed on its own account
#
# Everything else - a bad key, a retired model, a malformed request - fails the
# same way every time, so retrying only wastes the quota and delays the error.
# 中文：這些是「等一下可能就好了」的錯誤。其他像 key 錯、模型下架，重試幾次都一樣。
RETRYABLE_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})


def _status_code(exc: Exception):
    """Pull an HTTP status off an exception, whichever way it carries one."""
    for holder in (exc, getattr(exc, "response", None)):
        code = getattr(holder, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def is_retryable(exc: Exception) -> bool:
    """Decide from the status code, not from words in the message.

    This used to be `"429" in str(e) or "rate" in str(e).lower()`, which is wrong
    in both directions:

      - "Failed to generate completion" matches, because "gene-RATE-" contains
        "rate". So does "Inaccurate". Those would be retried for five minutes.
      - OpenRouter's actual rate-limit message is "Provider returned error",
        which contains neither "rate" nor "429". It was caught only because the
        status happened to appear elsewhere in the serialised metadata.

    中文：舊的字串比對兩邊都會錯——"generate" 裡有 "rate" 會被誤判成 rate limit，
    而真正的 429 訊息 "Provider returned error" 裡反而一個關鍵字都沒有。
    """
    status = _status_code(exc)
    if status is not None:
        return status in RETRYABLE_STATUS_CODES
    # No status at all means the request never got an answer: a dropped
    # connection or a client-side timeout. Both are worth another go.
    return isinstance(exc, (APITimeoutError, APIConnectionError))


# Enough attempts that RETRY_DEADLINE_SECONDS is what actually stops us.
# With base_delay=1 and max_delay=60 the waits go 1, 2, 4, 8, 16, 32, 60, 60...
# so 8 attempts can only ever total ~126s - the 300s deadline was unreachable and
# therefore meaningless. The deadline is the limit that was chosen deliberately;
# max_retries is only here to bound how many requests hit a saturated pool.
# 中文：原本 8 次重試最多只會等到 126 秒，300 秒的 deadline 根本碰不到、等於沒作用。
RETRY_MAX_ATTEMPTS = 12


def retry_with_backoff(
    max_retries=RETRY_MAX_ATTEMPTS,
    base_delay=1.0,
    max_delay=RETRY_MAX_DELAY_SECONDS,
    deadline=RETRY_DEADLINE_SECONDS,
):
    """Retry rate-limited calls with exponential backoff, jitter and a deadline.

    Three separate limits, because they stop three different things:
      max_retries  caps how many requests we fire at an already-saturated pool
      max_delay    stops the exponential from growing into absurd single waits
      deadline     caps total wall-clock time, so a caller has a bound it can
                   reason about instead of an open-ended product of the other two

    Without the deadline, 8 attempts at doubling delays is 'up to roughly four
    minutes' only if you work it out by hand - and it changes silently whenever
    someone edits max_retries. The deadline states the bound directly.

    中文：三個限制各自擋不同的東西。deadline 讓「最多等多久」是一個講得出來的
    數字，而不是另外兩個參數相乘後的副作用。
    """
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            started = time.monotonic()
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if not is_retryable(e) or attempt == max_retries - 1:
                        raise
                    # Jitter matters more here than with a per-key limit: every
                    # free user retrying on the same schedule re-collides on the
                    # same pool.
                    # 中文：所有人用同一個池子，沒有 jitter 就會一起重試、一起撞。
                    delay = min(base_delay * (2 ** attempt), max_delay) + random.uniform(0, 1)
                    if time.monotonic() - started + delay > deadline:
                        raise
                    status = _status_code(e)
                    label = status if status is not None else type(e).__name__
                    print(f"  [{label}] retry {attempt + 1}, waiting {delay:.1f}s...")
                    time.sleep(delay)
        return wrapper
    return decorator


# ---------------------------------------------------------------------------
# 0b. Guard against a response that carries no usable choice
# ---------------------------------------------------------------------------
class EmptyResponseError(RuntimeError):
    """The provider answered 200 but with no choice to read.

    Observed for real: one call to nemotron returned a well-formed response whose
    `choices` was None, and the next identical call worked. Indexing choices[0]
    blindly turns that hiccup into `TypeError: 'NoneType' object is not
    subscriptable`, raised from inside scoring, which says nothing about what
    actually went wrong.

    中文：provider 偶爾會回 200 但 choices 是 None。直接取 [0] 會噴一個
    看不出原因的 TypeError，所以這裡換成講得清楚的錯誤。
    """


def _usage(response) -> dict:
    """Token counts and cost for one call, flattened.

    reasoning_tokens is kept separately from the total because it is the number
    that explains a truncation: a model can spend its whole budget thinking and
    return no content at all, which looks identical to a badly written prompt
    until you see where the tokens went.
    中文：reasoning tokens 要分開存——被截斷時，看這個數字才知道額度花去哪了。
    """
    usage = getattr(response, "usage", None)
    if usage is None:
        return {
            "tokens": None, "prompt_tokens": None, "completion_tokens": None,
            "reasoning_tokens": None, "cost": None,
        }

    details = getattr(usage, "completion_tokens_details", None)
    return {
        "tokens": getattr(usage, "total_tokens", None),
        # Input and output are priced differently - roughly 4x apart on this
        # model - so a total alone cannot be turned back into a cost. Stored
        # because a token count cannot be recovered after the fact: the call is
        # gone, and no one can be asked what it used.
        # 中文：輸入和輸出價錢差快 4 倍，只有總和換算不回成本。
        # 而且 token 數事後補不回來——那次呼叫已經結束了。
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
        "reasoning_tokens": getattr(details, "reasoning_tokens", None),
        # OpenRouter reports what the call actually cost. A free model reports
        # 0.0, which is not the same as "unknown" - None means the provider did
        # not say.
        # 中文：0.0 是「免費」，None 是「provider 沒講」，兩者不同。
        "cost": getattr(usage, "cost", None),
    }


def _first_choice(response, model: str):
    choices = getattr(response, "choices", None)
    if not choices:
        raise EmptyResponseError(
            f"{model} returned a response with no choices; nothing to score"
        )
    return choices[0]


# ---------------------------------------------------------------------------
# 1. Test cases (unchanged from v1)
# ---------------------------------------------------------------------------
TEST_CASES = [
    {
        "id": "tc001",
        "prompt_template": "用一句話總結這篇股票新聞：{input}",
        "input": "Meta 公布 2026 年第二季財報，營收年增 28% 優於預期，但受訴訟與資遣費用墊高支出影響，每股盈餘大幅低於預期，股價盤後重挫近 8%。",
        "expected_keywords": ["Meta", "營收", "EPS"],
        # Was "重挫近一成" (nearly 10%) until 2026-11-05, while the input says
        # 近 8%. Found by the judge check: with the source in its prompt, the
        # judge scored this reference against itself at 0.8 and named the number.
        # 中文：原本寫「近一成」，跟原文的近 8% 不符；是裁判檢驗抓出來的。
        "reference_answer": "Meta 第二季營收成長優於預期，但一次性費用拖累每股盈餘大幅遜於預期，股價盤後重挫近 8%。",
    },
    {
        "id": "tc002",
        "prompt_template": "用一句話總結這篇股票新聞：{input}",
        "input": "聯準會暗示今年可能再降息一次，科技股全面上漲。",
        "expected_keywords": ["降息", "科技股"],
        "reference_answer": "聯準會釋出年內可能再次降息的訊號，帶動科技股普遍上揚。",
    },
    {
        "id": "tc003",
        "prompt_template": "解釋這個財經名詞給新手聽，限50字內：{input}",
        "input": "covered call",
        "expected_keywords": ["選擇權", "股票"],
        "reference_answer": "持有股票的同時賣出該股票的買權，賺取權利金收入，代價是漲幅超過履約價的部分要放棄。",
    },
]


# ---------------------------------------------------------------------------
# 2. Call the model (now via OpenRouter, with retries)
# ---------------------------------------------------------------------------
@retry_with_backoff()
def run_case(
    case: dict, model: str = GEN_MODEL, temperature: float = GEN_TEMPERATURE
) -> dict:
    """Generate one answer. Returns the text plus why generation stopped.

    Returns a dict rather than a bare string because `content` can legitimately
    be None: a reasoning model that spends its whole budget thinking returns
    finish_reason="length" and no content at all. Scoring None crashes, and
    scoring "" silently produces keyword=0 and a terrible judge score - which
    reads as a catastrophic prompt regression when nothing about the prompt
    changed. finish_reason is what separates those two stories.

    中文：content 可能是 None（reasoning model 把額度用完）。直接算分會 crash，
    當成空字串又會變成假的大幅退步。finish_reason 才分得出來是哪一種。
    """
    prompt = case["prompt_template"].format(input=case["input"])
    pinned = GEN_PROVIDERS.get(model)
    response = client.chat.completions.create(
        model=model,
        max_tokens=GEN_MAX_TOKENS,
        temperature=temperature,
        messages=[{"role": "user", "content": prompt}],
        **({"extra_body": {"provider": pinned}} if pinned else {}),
    )
    choice = _first_choice(response, model)
    return {
        "output": (choice.message.content or "").strip(),
        "finish_reason": choice.finish_reason,
        "usage": _usage(response),
    }


# ---------------------------------------------------------------------------
# 3a. Keyword match (unchanged) - the control group
# ---------------------------------------------------------------------------
def score_keyword_match(output: str, expected_keywords: list[str]) -> float:
    hits = sum(1 for kw in expected_keywords if kw in output)
    return hits / len(expected_keywords)


# ---------------------------------------------------------------------------
# 3b. LLM-as-judge (a different OpenRouter model than the generator, with retries)
# ---------------------------------------------------------------------------
# The template is a named constant, and fingerprinted, because a judge check
# (app/judge_check.py) only describes the exact model AND prompt it was run
# with. Editing this text silently invalidates every stored check; the hash
# makes that visible instead of silent.
# 中文：裁判檢驗只對「那個模型 + 那段 prompt」成立。改了這段文字，舊的檢驗就不算數，
# 用 hash 讓這件事看得見。
#
# Why the judge sees the source text and is told what to penalise
# (2026-11-05, scripts/check_judge.py with gpt-4.1). The previous prompt gave
# only the reference answer and asked only about coverage. It caught 3 of 7
# planted defects, and the 4 misses had two causes:
#   - It could not see them: "28%" written as "18%" scored 0.9, because the
#     reference never mentions 28%. Only the source makes a number checkable.
#   - It saw them and was not asked to care: its own reason named an added
#     claim and an overstated "hinted" -> "announced", and still gave 0.9,
#     because adding or overstating does not reduce coverage.
# The last rule (same meaning, different words, no penalty) keeps the stricter
# prompt from punishing a good answer for paraphrasing.
# 中文：舊 prompt 只給參考答案、只問涵蓋率，7 個錯抓到 3 個。漏掉的原因有兩種：
# 看不到（參考答案裡沒有那個數字），和看到了但規則沒要求扣分。
# 最後一條是為了不讓變嚴格的規則誤扣「只是換句話說」的好答案。
JUDGE_PROMPT_TEMPLATE = """你是一個嚴格但公正的評分員。請根據「原文」和「參考答案」，評估「模型輸出」這份摘要。

原文：{source}
參考答案：{reference_answer}
模型輸出：{output}

評分時同時檢查兩件事：
1. 涵蓋：模型輸出是否涵蓋了參考答案的核心資訊。
2. 忠實：模型輸出的每一句話是否都有原文支持。下列情況都要扣分：
   - 數字、次數或方向與原文不符
   - 加入原文沒有的資訊或推論
   - 把原文中不確定的說法（例如「暗示」「可能」）寫成確定的事
用詞不同但意思相同，不扣分。

請只回傳一個 JSON 物件，不要有其他文字，格式如下：
{{"score": 0到1之間的浮點數, "reason": "一句話說明理由"}}"""
JUDGE_PROMPT_SHA = hashlib.sha256(JUDGE_PROMPT_TEMPLATE.encode("utf-8")).hexdigest()[:12]


@retry_with_backoff()
def score_llm_judge(output: str, reference_answer: str, *, source: str,
                    model: str = JUDGE_MODEL) -> dict:
    """source is keyword-only and required: scoring without it would quietly
    bring back the blind spot it exists to close."""
    judge_prompt = JUDGE_PROMPT_TEMPLATE.format(
        source=source, reference_answer=reference_answer, output=output,
    )

    response = client.chat.completions.create(
        model=model,
        max_tokens=JUDGE_MAX_TOKENS,
        temperature=0,
        messages=[{"role": "user", "content": judge_prompt}],
    )
    choice = _first_choice(response, model)
    # Keep finish_reason: if the judge runs out of budget, a model that
    # emits reasoning first gets truncated. Truncation and malformed output look
    # identical in the DB (both score=None) but the fixes are opposite - raise
    # max_tokens versus rewrite the judge prompt.
    # 中文：截斷和格式寫壞在 DB 裡長得一樣，但修法完全不同。
    finish_reason = choice.finish_reason
    raw = (choice.message.content or "").strip()
    cleaned = re.sub(r"^```json\s*|\s*```$", "", raw)
    try:
        parsed = json.loads(cleaned)
        score, reason = float(parsed["score"]), parsed.get("reason", "")
    except (json.JSONDecodeError, KeyError, ValueError):
        score, reason = None, f"[parse failed] raw output: {raw[:100]}"
    # Keep raw on success too. Previously only failures kept a fragment, which
    # meant keeping evidence exactly when it is least understood and discarding
    # it when it is best understood - leaving nothing to re-measure judge
    # consistency against.
    # 中文：原本只在失敗時留殘骸，成功時全刪，之後要重評就沒東西可用。
    return {
        "score": score,
        "reason": reason,
        "finish_reason": finish_reason,
        "raw": raw,
        "usage": _usage(response),
    }


# ---------------------------------------------------------------------------
# 3c. Embedding similarity (unchanged; local model, so no rate limit applies)
# ---------------------------------------------------------------------------
def score_embedding_similarity(output: str, reference_answer: str) -> float:
    emb1 = embed_model.encode(output, convert_to_tensor=True)
    emb2 = embed_model.encode(reference_answer, convert_to_tensor=True)
    return round(util.cos_sim(emb1, emb2).item(), 4)


# ---------------------------------------------------------------------------
# 4. Run the loop once
# ---------------------------------------------------------------------------
def main():
    results = []
    for case in TEST_CASES:
        print(f"running {case['id']} ...")
        generated = run_case(case)
        output = generated["output"]
        if generated["finish_reason"] == "length":
            print(f"  [warning] generation was truncated (finish_reason=length)")

        kw_score = score_keyword_match(output, case["expected_keywords"])
        judge_result = score_llm_judge(output, case["reference_answer"], source=case["input"])
        embed_score = score_embedding_similarity(output, case["reference_answer"])

        result = {
            "test_case_id": case["id"],
            "input": case["input"],
            "output": output,
            "reference_answer": case["reference_answer"],
            "score_keyword": kw_score,
            "score_llm_judge": judge_result["score"],
            "judge_reason": judge_result["reason"],
            "score_embedding": embed_score,
            "gen_finish_reason": generated["finish_reason"],
            "gen_model": GEN_MODEL,
            "judge_model": JUDGE_MODEL,
            "judge_prompt_sha": JUDGE_PROMPT_SHA,
            "timestamp": datetime.now().isoformat(),
        }
        results.append(result)

        print(f"  output:          {output[:60]}...")
        print(f"  keyword score:   {kw_score:.2f}")
        print(f"  llm judge score: {judge_result['score']}  ({judge_result['reason']})")
        print(f"  embedding score: {embed_score:.4f}\n")

    out_path = "eval_results_v2.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"results written to {out_path}")

    print("\n=== comparison of the three scoring methods ===")
    print(f"{'case':<8}{'keyword':<10}{'judge':<10}{'embedding':<10}")
    for r in results:
        judge_str = f"{r['score_llm_judge']:.2f}" if r['score_llm_judge'] is not None else "N/A"
        print(f"{r['test_case_id']:<8}{r['score_keyword']:<10.2f}{judge_str:<10}{r['score_embedding']:<10.4f}")


if __name__ == "__main__":
    main()
