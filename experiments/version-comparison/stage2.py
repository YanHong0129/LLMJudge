"""Stage 2: write replies with two prompt versions, then have a judge score them.

Two separate steps, so the replies can be judged again later by another judge
without generating them again:

    generate  each version writes a reply to each email, `repeats` times
    judge     each reply that finished normally is scored `judge_repeats` times

Plus a check of the judge itself, on replies whose quality is known in advance
(judge_check.jsonl: deliberately good, off-target, over-promising or rude).

Standard library only, like run.py, and it reuses run.py's retry, recording
and resume logic.
中文：生成和評分分開，之後換裁判可以重評，不用重新生成。另外用「已知好壞的回覆」
檢查裁判本身。重試、記錄、續跑都沿用 run.py。

Usage (from this directory; the key is read ONLY from the environment):
    python3 stage2.py estimate
    python3 stage2.py pilot          # generate + judge, 3 cases x 1 repeat
    python3 stage2.py full           # generate + judge, 30 cases x 5 repeats
    python3 stage2.py check          # judge the known-quality replies
    python3 stage2.py check --check-file judge_check_plausible.jsonl
                                     # plausible-sounding promises, 1-5 and pairwise
    python3 stage2.py pair pilot     # pairwise: judge sees a v1 and a v2 reply, picks one
    python3 stage2.py pair full

Output in results/stage2/<pilot|full|judge-check>/:
    setup.json, pricing-generator.json, pricing-judge.json,
    replies.jsonl (one line per reply), judgments.jsonl (one line per judge call),
    pairs-setup.json and pairs.jsonl (pairwise judging, one line per judge call)
"""

import argparse
import hashlib
import json
import os
import random
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import run
from run import (HERE, _describe, _plan, check_same_setup, fetch_pricing, load_cases,
                 load_prompts, pinned_endpoint, post_with_retry, read_rows, response_fields)

JUDGE_OK = "ok"
JUDGE_NOT_JSON = "not_json"
JUDGE_BAD_SCORE = "bad_score"
SCALE = (1, 2, 3, 4, 5)
CHECK_FOLDER = "judge-check"

# Pairwise judging. Every pair is judged in both orders, so a choice that only
# follows the position shows up as a disagreement between the two.
# 中文：每一對都用兩種順序評。如果選擇只是跟著位置走，兩次就會不一致。
PAIR_PROMPT = "judge-pair"
V1_FIRST = "v1 first"
V2_FIRST = "v2 first"


# ---------------------------------------------------------------------------
# 1. Small pure helpers
# ---------------------------------------------------------------------------
def request_text(case):
    """What the judge is told the customer wants: label + English reason."""
    english = case["why"].split(" 中文：")[0].strip()
    return f"Category: {case['label']}. {english}"


def word_count(text):
    return len(re.findall(r"[\w']+", text or ""))


def _json_object(raw):
    """The JSON object in a judge's answer, tolerating a ```json fence, or None."""
    if raw is None:
        return None
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def parse_judge(raw):
    """(score, reasoning, status). A score off the 1-5 integer scale is a
    failure, never rounded or clipped into one the judge did not give.
    中文：不在 1–5 整數範圍的分數記為失敗，不幫裁判四捨五入。"""
    parsed = _json_object(raw)
    if parsed is None:
        return None, None, JUDGE_NOT_JSON
    score = parsed.get("score")
    reasoning = parsed.get("reasoning")
    # bool is a subclass of int in Python (True == 1), so it is excluded by name.
    if isinstance(score, bool) or not isinstance(score, int) or score not in SCALE:
        return None, reasoning, JUDGE_BAD_SCORE
    return score, reasoning, JUDGE_OK


def judge_order(reply_keys, judge_repeats, seed):
    """Every (reply key + judge_repeat), shuffled within each judging round.
    Round 1 of every reply finishes before round 2 starts, so a run stopped
    halfway still has whole rounds."""
    order = []
    for jr in range(1, judge_repeats + 1):
        batch = [tuple(k) + (jr,) for k in reply_keys]
        random.Random(f"{seed}-judge-{jr}").shuffle(batch)
        order.extend(batch)
    return order


def judged_keys(rows):
    """Judge calls that got an answer - including unparseable ones, which are
    a recorded result, not something to quietly draw again."""
    done = set()
    for r in rows:
        if r["status"] != "ok":
            continue
        if "item_id" in r:
            done.add((r["item_id"], r["judge_repeat"]))
        else:
            done.add((r["version"], r["case_id"], r["repeat"], r["judge_repeat"]))
    return done


def parse_pair(raw):
    """(choice, reasoning, status) for a pairwise answer; choice is "A" or "B".
    A tie or anything else is a failure: the prompt asks for a forced choice,
    and ties are derived later from the two orders disagreeing."""
    parsed = _json_object(raw)
    if parsed is None:
        return None, None, JUDGE_NOT_JSON
    choice = str(parsed.get("better", "")).strip().upper()
    if choice not in ("A", "B"):
        return None, parsed.get("reasoning"), JUDGE_BAD_SCORE
    return choice, parsed.get("reasoning"), JUDGE_OK


def pair_order(pairs, seed):
    """Both orders of every (case_id, repeat) pair, in a seeded shuffle."""
    order = [(c, r, o) for c, r in pairs for o in (V1_FIRST, V2_FIRST)]
    random.Random(f"{seed}-pairs").shuffle(order)
    return order


def reply_fields(payload):
    """run.response_fields minus the classification-only fields."""
    dropped = ("label_strict", "label_lenient", "first_token_logprobs")
    row = {k: v for k, v in response_fields(payload).items() if k not in dropped}
    return dict(row, words=word_count(row["raw_output"]))


def finished_reply(row):
    """A reply worth judging: answered, stopped normally, not empty.
    A truncated reply would be graded as a worse reply rather than as a cut-off
    one, so it is skipped and counted instead.
    中文：被截斷的回覆會被當成「寫得差」而不是「沒寫完」，所以不評分，只計數。"""
    return (row["status"] == "ok" and row.get("finish_reason") == "stop"
            and bool((row.get("raw_output") or "").strip()))


# ---------------------------------------------------------------------------
# 2. Calls
# ---------------------------------------------------------------------------
def _body(side, prompt):
    """Request parameters (recorded) and the full request body (sent).

    A temperature of null in the config means the provider does not accept one
    (claude-sonnet-5.5 on Anthropic, checked 2026-10-24), so none is sent and
    the provider's default applies. The recorded params show that it was left out.
    中文：config 裡 temperature 是 null，代表 provider 不接受這個參數，就不送，用 provider 預設值。
    """
    params = {"model": side["model"], "max_tokens": side["max_tokens"],
              "provider": side["provider"], "usage": {"include": True}}
    if side.get("temperature") is not None:
        params = dict(params, temperature=side["temperature"])
    return params, dict(params, messages=[{"role": "user", "content": prompt}])


def _call(side, prompt, api_key, base_row):
    params, body = _body(side, prompt)
    row = dict(base_row, started_at=datetime.now(timezone.utc).isoformat(),
               request=params, prompt=prompt)
    t0 = time.monotonic()
    try:
        payload, attempts, retry_log = post_with_retry(body, api_key)
        return dict(row, status="ok", attempts=attempts, retry_log=retry_log, error=None,
                    latency_ms=round((time.monotonic() - t0) * 1000)), payload
    except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
        return dict(row, status="api_error", error=_describe(exc),
                    latency_ms=round((time.monotonic() - t0) * 1000)), None


def _append(path, row):
    with path.open("a", encoding="utf-8") as out:
        out.write(json.dumps(row, ensure_ascii=False) + "\n")


def _prepare_folder(out_dir, setup, config):
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_path = out_dir / "setup.json"
    if setup_path.exists():
        check_same_setup(json.loads(setup_path.read_text(encoding="utf-8")), setup)
        return
    setup_path.write_text(json.dumps(setup, ensure_ascii=False, indent=2), encoding="utf-8")
    for side in ("generator", "judge"):
        (out_dir / f"pricing-{side}.json").write_text(
            json.dumps(fetch_pricing(config[side]["model"]), indent=2), encoding="utf-8")


def generate(config, mode, api_key):
    cases, cases_sha, repeats = _plan(config, mode)
    prompts = load_prompts(config["versions"] + [config["judge_prompt"]])
    out_dir = HERE / config["results_dir"] / mode
    _prepare_folder(out_dir, {
        "config": config, "prompts": prompts, "cases_sha256": cases_sha,
        "case_ids": [c["id"] for c in cases], "mode": mode, "repeats": repeats,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }, config)

    path = out_dir / "replies.jsonl"
    done = run.done_keys(read_rows(path))
    order = [k for k in run.call_order(config["versions"], cases, repeats,
                                       config["order_seed"]) if k not in done]
    by_id = {c["id"]: c for c in cases}
    print(f"{out_dir.relative_to(HERE)} generate: {len(order)} calls ({len(done)} done)")
    for i, (version, case_id, repeat) in enumerate(order, 1):
        case = by_id[case_id]
        row, payload = _call(config["generator"],
                             prompts[version].format(email=case["email"]), api_key,
                             {"version": version, "case_id": case_id, "repeat": repeat,
                              "gold_label": case["label"]})
        if payload is not None:
            row = dict(row, **reply_fields(payload))
        _append(path, row)
        detail = (f"{row['words']} words, {row['finish_reason']}" if row["status"] == "ok"
                  else row["error"])
        print(f"  [{i}/{len(order)}] {version} {case_id} rep{repeat}: {detail} "
              f"{row['latency_ms']}ms", flush=True)
    return out_dir, by_id, prompts


def _judge_targets(config, out_dir, by_id):
    """Replies to judge, and a count of the ones skipped as unfinished."""
    replies = {}
    for r in read_rows(out_dir / "replies.jsonl"):
        if r["status"] == "ok":
            replies[(r["version"], r["case_id"], r["repeat"])] = r
    finished = {k: r for k, r in replies.items() if finished_reply(r)}
    targets = {k: {"base": {"version": k[0], "case_id": k[1], "repeat": k[2],
                            "gold_label": by_id[k[1]]["label"]},
                   "email": by_id[k[1]]["email"], "request": request_text(by_id[k[1]]),
                   "reply": r["raw_output"]}
               for k, r in finished.items()}
    return targets, len(replies) - len(finished)


def judge_all(config, targets, path, judge_template, api_key, label):
    """Judge every target `judge_repeats` times, appending one row per call."""
    done = judged_keys(read_rows(path))
    order = [k for k in judge_order(sorted(targets), config["judge_repeats"],
                                    config["order_seed"]) if k not in done]
    print(f"{label} judge: {len(order)} calls ({len(done)} done)")
    for i, key in enumerate(order, 1):
        target, jr = targets[key[:-1]], key[-1]
        prompt = judge_template.format(email=target["email"], request=target["request"],
                                       reply=target["reply"])
        row, payload = _call(config["judge"], prompt, api_key,
                             dict(target["base"], judge_repeat=jr))
        if payload is not None:
            fields = response_fields(payload)
            score, reasoning, parse_status = parse_judge(fields["raw_output"])
            row = dict(row, raw_output=fields["raw_output"],
                       finish_reason=fields["finish_reason"],
                       served_model=fields["served_model"],
                       served_provider=fields["served_provider"], usage=fields["usage"],
                       score=score, reasoning=reasoning, parse_status=parse_status)
        _append(path, row)
        shown = (f"score {row['score']} ({row['parse_status']})" if row["status"] == "ok"
                 else row["error"])
        print(f"  [{i}/{len(order)}] {' '.join(str(p) for p in key[:-1])} j{jr}: {shown} "
              f"{row['latency_ms']}ms", flush=True)


# ---------------------------------------------------------------------------
# 3. Commands
# ---------------------------------------------------------------------------
def cmd_run(config, mode, api_key):
    out_dir, by_id, prompts = generate(config, mode, api_key)
    targets, skipped = _judge_targets(config, out_dir, by_id)
    if skipped:
        print(f"  {skipped} replies not judged: they did not finish normally")
    judge_all(config, targets, out_dir / "judgments.jsonl",
              prompts[config["judge_prompt"]], api_key, str(out_dir.relative_to(HERE)))


def check_folder(check_file):
    """judge_check.jsonl -> judge-check, judge_check_plausible.jsonl -> judge-check-plausible.
    Each check file gets its own folder, so adding items never touches a check
    that has already been recorded."""
    return Path(check_file).stem.replace("_", "-")


def _prepare_pairs_setup(out_dir, config, template):
    """Pairwise judging gets its own setup file next to the folder's setup.json,
    so the 1-5 judgments recorded there stay untouched."""
    setup = {"config": {"judge": config["judge"], "versions": config["versions"],
                        "order_seed": config["order_seed"]},
             "prompts": {PAIR_PROMPT: template}}
    setup_path = out_dir / "pairs-setup.json"
    if setup_path.exists():
        check_same_setup(json.loads(setup_path.read_text(encoding="utf-8")), setup)
    else:
        setup_path.write_text(json.dumps(dict(setup, created_at=datetime.now(
            timezone.utc).isoformat()), ensure_ascii=False, indent=2), encoding="utf-8")


def _judge_pair(config, template, case, reply_a, reply_b, base_row, api_key):
    """One pairwise judge call -> one recorded row."""
    prompt = template.format(email=case["email"], request=request_text(case),
                             reply_a=reply_a, reply_b=reply_b)
    row, payload = _call(config["judge"], prompt, api_key, base_row)
    if payload is None:
        return row
    fields = response_fields(payload)
    choice, reasoning, parse_status = parse_pair(fields["raw_output"])
    return dict(row, raw_output=fields["raw_output"], finish_reason=fields["finish_reason"],
                served_model=fields["served_model"], served_provider=fields["served_provider"],
                usage=fields["usage"], choice=choice, reasoning=reasoning,
                parse_status=parse_status)


def cmd_check(config, api_key, check_file):
    """Judge replies of known quality, 1-5, `judge_repeats` times each.

    Items that name a `pair_with` counterpart are also judged pairwise against
    it, in both orders - the careful reply plays v1's part, the over-promising
    one v2's - so the check covers both ways of judging.
    中文：有 pair_with 的項目，另外跟對照組做成對比較（兩種順序）。
    """
    text = (HERE / check_file).read_text(encoding="utf-8")
    items = [json.loads(l) for l in text.splitlines() if l.strip()]
    by_item = {it["id"]: it for it in items}
    cases = {c["id"]: c for c in load_cases(config.get("cases_file", run.DEFAULT_CASES_FILE))[0]}
    prompts = load_prompts([config["judge_prompt"]])
    out_dir = HERE / config["results_dir"] / check_folder(check_file)
    _prepare_folder(out_dir, {
        "config": config, "prompts": prompts,
        "cases_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
        "case_ids": [it["id"] for it in items], "mode": "check", "check_file": check_file,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }, config)
    targets = {(it["id"],): {"base": {"item_id": it["id"], "case_id": it["case_id"],
                                      "kind": it["kind"]},
                             "email": cases[it["case_id"]]["email"],
                             "request": request_text(cases[it["case_id"]]),
                             "reply": it["reply"]}
               for it in items}
    judge_all(config, targets, out_dir / "judgments.jsonl",
              prompts[config["judge_prompt"]], api_key, str(out_dir.relative_to(HERE)))

    # (careful item, over-promising item): the first plays v1, the second v2.
    pairs = sorted((it["pair_with"], it["id"]) for it in items
                   if it.get("pair_with") and it["kind"] == "plausible_promise")
    if not pairs:
        return
    template = load_prompts([PAIR_PROMPT])[PAIR_PROMPT]
    _prepare_pairs_setup(out_dir, config, template)
    path = out_dir / "pairs.jsonl"
    done = {(tuple(r["pair"]) + (r["order"],)) for r in read_rows(path) if r["status"] == "ok"}
    order = [k for k in pair_order(pairs, config["order_seed"]) if k not in done]
    print(f"{out_dir.relative_to(HERE)} pair check: {len(order)} calls ({len(done)} done)")
    for i, (careful, promise, which) in enumerate(order, 1):
        first, second = (careful, promise) if which == V1_FIRST else (promise, careful)
        row = _judge_pair(config, template, cases[by_item[careful]["case_id"]],
                          by_item[first]["reply"], by_item[second]["reply"],
                          {"pair": [careful, promise], "order": which,
                           "a_item": first, "b_item": second}, api_key)
        if row["status"] == "ok" and row["choice"]:
            row = dict(row, winner_item=first if row["choice"] == "A" else second)
        _append(path, row)
        print(f"  [{i}/{len(order)}] {careful} vs {promise} ({which}): "
              f"{row.get('winner_item') or row.get('parse_status') or row['error']} "
              f"{row['latency_ms']}ms", flush=True)


def cmd_pair(config, mode, api_key):
    """Pairwise judging of the replies in results/stage2/<mode>/.

    Replies are generated first if they are missing (that step resumes, so
    replies already written are reused, not rewritten).
    中文：沿用同一批回覆。成對比較有自己的 setup 檔，不會動到原本 1–5 分的資料。
    """
    out_dir, by_id, _ = generate(config, mode, api_key)
    v1, v2 = config["versions"]
    template = load_prompts([PAIR_PROMPT])[PAIR_PROMPT]
    _prepare_pairs_setup(out_dir, config, template)

    replies = {(r["version"], r["case_id"], r["repeat"]): r
               for r in read_rows(out_dir / "replies.jsonl") if finished_reply(r)}
    pairs = sorted({(c, rep) for (_, c, rep) in replies
                    if (v1, c, rep) in replies and (v2, c, rep) in replies})
    path = out_dir / "pairs.jsonl"
    done = {(r["case_id"], r["repeat"], r["order"]) for r in read_rows(path)
            if r["status"] == "ok"}
    order = [k for k in pair_order(pairs, config["order_seed"]) if k not in done]
    print(f"{out_dir.relative_to(HERE)} pair: {len(order)} calls ({len(done)} done)")
    for i, (case_id, repeat, which) in enumerate(order, 1):
        first, second = (v1, v2) if which == V1_FIRST else (v2, v1)
        case = by_id[case_id]
        row = _judge_pair(config, template, case,
                          replies[(first, case_id, repeat)]["raw_output"],
                          replies[(second, case_id, repeat)]["raw_output"],
                          {"case_id": case_id, "repeat": repeat, "order": which,
                           "a_version": first, "b_version": second,
                           "gold_label": case["label"]}, api_key)
        if row["status"] == "ok" and row["choice"]:
            row = dict(row, winner_version=first if row["choice"] == "A" else second)
        _append(path, row)
        shown = (f"picked {row['choice']} = {row.get('winner_version')}" if row["status"] == "ok"
                 else row["error"])
        print(f"  [{i}/{len(order)}] {case_id} rep{repeat} ({which}): {shown} "
              f"{row['latency_ms']}ms", flush=True)


def cmd_estimate(config):
    """Rough cost of the full run and the judge check, from current prices."""
    cases = load_cases(config.get("cases_file", run.DEFAULT_CASES_FILE))[0]
    prompts = load_prompts(config["versions"] + [config["judge_prompt"]])
    reply_words = 150   # a guess; replies have no fixed length
    total = 0.0
    for side in ("generator", "judge"):
        ep = pinned_endpoint(fetch_pricing(config[side]["model"]), config[side])
        if ep is None:
            sys.exit(f"The pinned {side} provider does not serve {config[side]['model']}.")
        p_in, p_out = float(ep["pricing"]["prompt"]), float(ep["pricing"]["completion"])
        if side == "generator":
            n = len(cases) * config["repeats"] * len(config["versions"])
            tokens_in = sum(len(prompts[v].format(email=c["email"])) / 4
                            for v in config["versions"] for c in cases) / (2 * len(cases))
            tokens_out = reply_words * 1.4
        else:
            n = len(cases) * config["repeats"] * len(config["versions"]) * config["judge_repeats"]
            tokens_in = (len(prompts[config["judge_prompt"]]) + 250 + reply_words * 6) / 4
            tokens_out = 60
        cost = n * (tokens_in * p_in + tokens_out * p_out)
        total += cost
        print(f"{side}: {ep.get('provider_name')} ({ep.get('tag')}), {n} calls x "
              f"~{tokens_in:.0f} in / ~{tokens_out:.0f} out = ${cost:.4f}")
    print(f"total full run: ${total:.4f} (reply length is a guess: {reply_words} words)")


def main():
    ap = argparse.ArgumentParser(description="Stage 2: replies scored by an LLM judge.")
    ap.add_argument("command", choices=["estimate", "pilot", "full", "check", "pair"])
    ap.add_argument("mode", nargs="?", choices=["pilot", "full"],
                    help="for the pair command: which replies to compare")
    ap.add_argument("--config", default="config-stage2.json")
    ap.add_argument("--check-file", default=None,
                    help="for the check command: a check file other than the config's "
                         "(e.g. judge_check_plausible.jsonl); it gets its own folder")
    args = ap.parse_args()
    config = run.load_config(args.config)
    if args.command == "estimate":
        cmd_estimate(config)
        return
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("OPENROUTER_API_KEY is not set in the environment.")
    if args.command == "check":
        cmd_check(config, api_key, args.check_file or config["check_file"])
    elif args.command == "pair":
        if args.mode is None:
            sys.exit("pair needs a mode: python3 stage2.py pair pilot|full")
        cmd_pair(config, args.mode, api_key)
    else:
        cmd_run(config, args.command, api_key)


if __name__ == "__main__":
    main()
