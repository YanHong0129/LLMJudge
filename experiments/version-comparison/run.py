"""Run the prompt-version comparison and record every call.

Standard library only - no openai, no dotenv - so this folder can be copied
anywhere with just Python 3.9+.
中文：只用標準庫，整個資料夾複製到別處、有 Python 就能跑。

Usage (from this directory; the key is read ONLY from the environment):
    export OPENROUTER_API_KEY=...       # never written to a file by this script
    python3 run.py estimate             # cost estimate, no paid calls
    python3 run.py pilot                # 3 cases x 1 repeat x 2 versions
    python3 run.py full                 # 30 cases x 5 repeats x 2 versions

    # the second run, which also records first-token logprobs:
    python3 run.py pilot --config config-logprobs.json
    python3 run.py pilot --config config-logprobs.json --temperature 1.0
    python3 run.py full  --config config-logprobs.json

Each run writes to <results_dir>/<pilot|full>[-t<temperature>]/, where
results_dir comes from the config (default: results):
    setup.json    the exact config, prompts and case-file hash used
    pricing.json  the provider's prices at the time of the run
    calls.jsonl   one line per API call, appended as soon as it returns

Running the same command again resumes: calls that already got an answer are
skipped, calls that only got an API error are tried again.
中文：中斷後重跑同一個指令會接著跑。已有回應的不重打，只有 API 錯誤的會重試。
"""

import argparse
import hashlib
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# Parsing (decision 4) and the logprob margin live in labels.py, shared with
# the analysis so a label means the same thing in both places. parse_strict
# and parse_lenient are imported here so run.parse_strict keeps working.
# 中文：解析規則放在 labels.py，跟分析程式共用。
from labels import (LP_OK, label_logprobs, logprobs_status, margin, p_wrong,
                    parse_lenient, parse_strict)

HERE = Path(__file__).resolve().parent
API_URL = "https://openrouter.ai/api/v1/chat/completions"


# ---------------------------------------------------------------------------
# 2. Call order (decision 6)
# ---------------------------------------------------------------------------
def call_order(versions, cases, repeats, seed):
    """Every (version, case_id, repeat), shuffled within each repeat.

    v1 and v2 calls are interleaved so that anything that changes over time -
    provider load, a backend swap - lands on both versions equally instead of
    being counted as a difference between them.
    中文：v1、v2 交錯執行，隨時間變化的因素會平均落在兩邊，不會被算成版本差距。
    """
    order = []
    for repeat in range(1, repeats + 1):
        batch = [(v, c["id"], repeat) for v in versions for c in cases]
        # A separate, seeded generator per repeat: the order is reproducible
        # and does not depend on how many random numbers were drawn elsewhere.
        random.Random(f"{seed}-{repeat}").shuffle(batch)
        order.extend(batch)
    return order


# ---------------------------------------------------------------------------
# 3. Retry with backoff - the same policy as app.evaluator.retry_with_backoff
# ---------------------------------------------------------------------------
RETRYABLE_STATUS_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})
RETRY_MAX_ATTEMPTS = 12
RETRY_BASE_DELAY = 1.0
RETRY_MAX_DELAY = 60.0
RETRY_DEADLINE_SECONDS = 300.0
REQUEST_TIMEOUT_SECONDS = 60


class ProviderError(Exception):
    """OpenRouter answered 200 but the body carried an error instead of choices."""

    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code


def is_retryable(exc):
    """Decide by status code, never by words in the message."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in RETRYABLE_STATUS_CODES
    if isinstance(exc, ProviderError):
        return exc.code in RETRYABLE_STATUS_CODES
    # No status at all: the request never got an answer.
    # 中文：沒有狀態碼代表請求根本沒拿到回應，值得再試。
    return isinstance(exc, (urllib.error.URLError, TimeoutError, ConnectionError))


def _describe(exc):
    """A short label for the record. Never the request, so never the key."""
    if isinstance(exc, urllib.error.HTTPError):
        return f"HTTP {exc.code}"
    if isinstance(exc, ProviderError):
        return f"provider error {exc.code}"
    return type(exc).__name__


def post_with_retry(body, api_key):
    """POST once, retrying transient failures. Returns (response, attempts, retry_log)."""
    data = json.dumps(body).encode("utf-8")
    started = time.monotonic()
    retry_log = []
    for attempt in range(1, RETRY_MAX_ATTEMPTS + 1):
        try:
            req = urllib.request.Request(
                API_URL, data=data, method="POST",
                headers={"Authorization": f"Bearer {api_key}",
                         "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            if payload.get("error") and not payload.get("choices"):
                err = payload["error"]
                raise ProviderError(err.get("code"), str(err.get("message", ""))[:200])
            return payload, attempt, retry_log
        except Exception as exc:  # noqa: BLE001 - classified right below
            if not is_retryable(exc) or attempt == RETRY_MAX_ATTEMPTS:
                raise
            # Jitter so parallel clients do not retry in lockstep.
            delay = min(RETRY_BASE_DELAY * 2 ** (attempt - 1), RETRY_MAX_DELAY)
            delay += random.uniform(0, 1)
            if time.monotonic() - started + delay > RETRY_DEADLINE_SECONDS:
                raise
            retry_log.append({"attempt": attempt, "error": _describe(exc),
                              "waited_s": round(delay, 1)})
            print(f"    [{_describe(exc)}] retry {attempt}, waiting {delay:.1f}s",
                  flush=True)
            time.sleep(delay)


# ---------------------------------------------------------------------------
# 4. Turning one response into one recorded row
# ---------------------------------------------------------------------------
def response_fields(payload):
    """Everything worth keeping from one response. Missing pieces become None.

    A response with no choices is recorded rather than crashed on: the
    provider did answer, and "it answered with nothing" is a result.
    中文：沒有 choices 也照記，「回了但是空的」本身就是一種結果。
    """
    choices = payload.get("choices") or []
    choice = choices[0] if choices else {}
    message = choice.get("message") or {}
    raw = message.get("content")
    usage = payload.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    return {
        "response_id": payload.get("id"),
        # What actually served the call, which may differ from what was asked.
        # 中文：實際服務的模型和 provider，可能跟請求的不一樣，所以要記。
        "served_model": payload.get("model"),
        "served_provider": payload.get("provider"),
        "raw_output": raw,
        "finish_reason": choice.get("finish_reason"),
        "native_finish_reason": choice.get("native_finish_reason"),
        "label_strict": parse_strict(raw),
        "label_lenient": parse_lenient(raw),
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "reasoning_tokens": details.get("reasoning_tokens"),
            "total_tokens": usage.get("total_tokens"),
            # USD as reported by OpenRouter. None means "not reported", which
            # is different from 0.0.
            # 中文：None 是「沒回報」，跟 0.0 不一樣。
            "cost": usage.get("cost"),
        },
        "first_token_logprobs": first_token_logprobs(choice),
    }


def first_token_logprobs(choice):
    """The first output token and its top alternatives, or None if not returned.

    Only the first token is kept because every label is a single token for
    this model (checked in the 2026-10-23 probe), so the first token's
    distribution IS the distribution over answers. Later tokens are the end
    of the answer, not a choice between labels.
    中文：每個標籤剛好都是一個 token，所以第一個 token 的機率分布就是
    「四個答案各有多少機率」。後面的 token 跟選哪個標籤無關。
    """
    content = (choice.get("logprobs") or {}).get("content") or []
    if not content:
        return None
    first = content[0]
    return {
        "token": first.get("token"),
        "logprob": first.get("logprob"),
        "top": [[t.get("token"), t.get("logprob")] for t in first.get("top_logprobs") or []],
    }


# ---------------------------------------------------------------------------
# 5. Files: setup snapshot, resume, append
# ---------------------------------------------------------------------------
def load_config(name="config.json"):
    return json.loads((HERE / name).read_text(encoding="utf-8"))


def run_folder(config, mode, temperature_override=None):
    """Where one run's files go.

    A temperature override gets its own folder, so a check at T=1.0 can never
    be mixed into the T=0.7 data.
    中文：改了 temperature 的試驗放在自己的資料夾，不會混進原本的資料。
    """
    name = mode if temperature_override is None else f"{mode}-t{temperature_override}"
    return HERE / config.get("results_dir", "results") / name


# The original 30 cases. A config can point at another file with "cases_file";
# the file's hash goes into setup.json, so a folder can never mix two case sets.
# 中文：預設讀原本的 30 題；config 可以用 cases_file 指定別的檔案。
DEFAULT_CASES_FILE = "cases.jsonl"


def load_cases(name=DEFAULT_CASES_FILE):
    path = HERE / name
    text = path.read_text(encoding="utf-8")
    cases = [json.loads(line) for line in text.splitlines() if line.strip()]
    return cases, hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_prompts(versions):
    return {v: (HERE / "prompts" / f"{v}.txt").read_text(encoding="utf-8")
            for v in versions}


# The fields that define the experiment. If any of them differs from the
# folder being resumed, the old and new calls are not the same experiment.
# 中文：這些欄位決定了「是哪個實驗」。跟既有資料夾不同就不能接著跑。
_SETUP_KEYS = ("config", "prompts", "cases_sha256", "case_ids")


def check_same_setup(old, new):
    changed = [k for k in _SETUP_KEYS if old.get(k) != new.get(k)]
    if changed:
        sys.exit(
            "The results folder was made with different settings "
            f"({', '.join(changed)}). Mixing them would put two experiments in "
            "one table. Move the old folder away, or restore the old settings."
        )


def read_rows(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def done_keys(rows):
    """Calls that got an answer. API-error rows do not count as done."""
    return {(r["version"], r["case_id"], r["repeat"]) for r in rows
            if r["status"] == "ok"}


def fetch_pricing(model):
    """Public endpoint list for the model; no key needed."""
    url = f"https://openrouter.ai/api/v1/models/{model}/endpoints"
    with urllib.request.urlopen(url, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
        return json.loads(resp.read().decode("utf-8"))["data"]


def pinned_endpoint(pricing, config):
    """The endpoint that the provider pin should route to, or None."""
    wanted = set(config["provider"]["order"])
    quants = set(config["provider"].get("quantizations") or [])
    for ep in pricing.get("endpoints", []):
        tag = (ep.get("tag") or "").split("/")[0]
        if tag in wanted and (not quants or ep.get("quantization") in quants):
            return ep
    return None


# ---------------------------------------------------------------------------
# 6. Commands
# ---------------------------------------------------------------------------
def _plan(config, mode):
    cases, cases_sha = load_cases(config.get("cases_file", DEFAULT_CASES_FILE))
    if mode == "pilot":
        wanted = config["pilot"]["case_ids"]
        cases = [c for c in cases if c["id"] in wanted]
        repeats = config["pilot"]["repeats"]
    else:
        repeats = config["repeats"]
    return cases, cases_sha, repeats


def cmd_estimate(config):
    """Estimate the full run's cost before spending anything.

    Uses real token counts from the pilot when it exists, otherwise a rough
    4-characters-per-token guess.
    中文：有小試驗資料就用實際 token 數，沒有就用「4 個字元約 1 個 token」粗估。
    """
    cases, _ = load_cases(config.get("cases_file", DEFAULT_CASES_FILE))
    prompts = load_prompts(config["versions"])
    ep = pinned_endpoint(fetch_pricing(config["model"]), config)
    if ep is None:
        sys.exit("The pinned provider does not currently serve this model.")
    price_in = float(ep["pricing"]["prompt"])
    price_out = float(ep["pricing"]["completion"])

    pilot_rows = [r for r in read_rows(run_folder(config, "pilot") / "calls.jsonl")
                  if r["status"] == "ok"]
    n_calls = len(cases) * config["repeats"]
    total = 0.0
    print(f"pinned endpoint: {ep.get('provider_name')} ({ep.get('tag')}), "
          f"input ${price_in * 1e6:.2f}/M, output ${price_out * 1e6:.2f}/M")
    for v in config["versions"]:
        avg_chars = sum(len(prompts[v].format(email=c["email"])) for c in cases) / len(cases)
        mine = [r for r in pilot_rows if r["version"] == v]
        if mine:
            # The 3 pilot emails are not typical in length, so their token
            # counts are not used directly. What the pilot measures is how many
            # characters make one token for this model; that ratio is applied
            # to all 30 prompts.
            # 中文：試驗的 3 封信長度不代表全部。這裡用試驗量出「幾個字元算一個
            # token」，再套用到 30 個 prompt 上。
            tokens_per_char = (sum(r["usage"]["prompt_tokens"] for r in mine)
                               / sum(len(r["prompt"]) for r in mine))
            avg_in = avg_chars * tokens_per_char
            avg_out = sum(r["usage"]["completion_tokens"] or 0 for r in mine) / len(mine)
            source = f"token ratio measured on {len(mine)} pilot calls"
        else:
            avg_in = avg_chars / 4
            avg_out = 3
            source = "characters / 4 guess"
        cost = n_calls * (avg_in * price_in + avg_out * price_out)
        total += cost
        print(f"  {v}: {n_calls} calls x ~{avg_in:.0f} in / ~{avg_out:.0f} out tokens "
              f"= ${cost:.4f}   ({source})")
    print(f"  total: ${total:.4f}  for {n_calls * len(config['versions'])} calls")


def cmd_run(config, mode, out_dir):
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("OPENROUTER_API_KEY is not set in the environment.")

    cases, cases_sha, repeats = _plan(config, mode)
    prompts = load_prompts(config["versions"])
    by_id = {c["id"]: c for c in cases}

    out_dir.mkdir(parents=True, exist_ok=True)
    setup = {
        "config": config, "prompts": prompts,
        "cases_sha256": cases_sha, "case_ids": [c["id"] for c in cases],
        "mode": mode, "repeats": repeats,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    setup_path = out_dir / "setup.json"
    if setup_path.exists():
        check_same_setup(json.loads(setup_path.read_text(encoding="utf-8")), setup)
    else:
        setup_path.write_text(json.dumps(setup, ensure_ascii=False, indent=2),
                              encoding="utf-8")
        # Prices at the time of the run, so the cost can be re-checked later.
        # 中文：存下當時的價格，事後可以核對費用。
        (out_dir / "pricing.json").write_text(
            json.dumps(fetch_pricing(config["model"]), indent=2), encoding="utf-8")

    calls_path = out_dir / "calls.jsonl"
    done = done_keys(read_rows(calls_path))
    order = [k for k in call_order(config["versions"], cases, repeats,
                                   config["order_seed"]) if k not in done]
    print(f"{out_dir.relative_to(HERE)}: {len(order)} calls to make "
          f"({len(done)} already done)")

    request_params = {
        "model": config["model"], "temperature": config["temperature"],
        "max_tokens": config["max_tokens"], "provider": config["provider"],
        # Ask OpenRouter to report the cost of each call in `usage`.
        "usage": {"include": True},
    }
    if config.get("logprobs"):
        # The probability of each candidate first token. Costs nothing extra:
        # no more tokens are generated, the provider just reports more.
        # 中文：要求回傳每個候選 token 的機率。不會多生成 token，不額外收費。
        request_params = dict(request_params, logprobs=True,
                              top_logprobs=config["top_logprobs"])
    with calls_path.open("a", encoding="utf-8") as out:
        for i, (version, case_id, repeat) in enumerate(order, 1):
            case = by_id[case_id]
            prompt = prompts[version].format(email=case["email"])
            body = dict(request_params,
                        messages=[{"role": "user", "content": prompt}])
            row = {
                "version": version, "case_id": case_id, "repeat": repeat,
                "gold_label": case["label"], "difficulty": case["difficulty"],
                "started_at": datetime.now(timezone.utc).isoformat(),
                "request": dict(request_params), "prompt": prompt,
            }
            t0 = time.monotonic()
            try:
                payload, attempts, retry_log = post_with_retry(body, api_key)
                row.update(status="ok", attempts=attempts, retry_log=retry_log,
                           error=None, **response_fields(payload))
            except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
                # Recorded as a row, so a failed call is visible in the data
                # instead of silently missing. A rerun will try it again.
                # 中文：失敗也寫一行，不會在資料裡憑空消失。重跑時會再試。
                row.update(status="api_error", error=_describe(exc))
            row["latency_ms"] = round((time.monotonic() - t0) * 1000)
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            out.flush()

            if row["status"] == "ok":
                mark = "OK " if row["label_strict"] == case["label"] else "XX "
                cost = row["usage"]["cost"]
                print(f"  [{i}/{len(order)}] {mark}{version} {case_id} rep{repeat}: "
                      f"{row['raw_output']!r} (gold {case['label']}) "
                      f"{_margin_text(row, config.get('logprobs'))}{row['latency_ms']}ms "
                      f"{'' if cost is None else f'${cost:.6f}'} "
                      f"via {row['served_provider']}", flush=True)
            else:
                print(f"  [{i}/{len(order)}] ERR {version} {case_id} rep{repeat}: "
                      f"{row['error']}", flush=True)


def _bounded_text(b, digits=2):
    if b is None:
        return "n/a"
    return {"at least": ">=", "at most": "<="}.get(b.bound, "") + f"{b.value:.{digits}f}"


def _margin_text(row, logprobs_requested):
    """'P(wrong) -6.08 margin 17.40 ' for the live log.

    Shows the per-row check result instead when the logprobs are missing or
    describe a different first token, so a bad row is visible while it runs.
    中文：逐筆檢查沒過的，直接在即時紀錄裡標出來。
    """
    if not logprobs_requested:
        return ""
    lp = row.get("first_token_logprobs")
    status = logprobs_status(lp, row.get("raw_output"))
    if status != LP_OK:
        return f"[logprobs {status}] "
    label_lps, floor = label_logprobs(lp["top"])
    gold = row["gold_label"]
    return (f"P(wrong) {_bounded_text(p_wrong(label_lps, gold, floor))} "
            f"margin {_bounded_text(margin(label_lps, gold, floor))} ")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("command", choices=["estimate", "pilot", "full"])
    ap.add_argument("--config", default="config.json",
                    help="config file in this directory (default: config.json)")
    ap.add_argument("--temperature", type=float, default=None,
                    help="override the config's temperature; results go to a "
                         "separate folder ending in -t<temperature>")
    args = ap.parse_args()
    config = load_config(args.config)
    if args.temperature is not None:
        # A new dict, so the loaded config is never changed in place.
        config = dict(config, temperature=args.temperature)
    if args.command == "estimate":
        cmd_estimate(config)
    else:
        cmd_run(config, args.command,
                run_folder(config, args.command, args.temperature))


if __name__ == "__main__":
    main()
