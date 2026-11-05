"""Turn results/<mode>/calls.jsonl into RESULTS.md.

Standard library only, like run.py.

The Observations section is generated entirely by this script from the data,
so rerunning it on the same calls.jsonl gives the same text. Interpretations
and limitations are written by a person in interpretations.md and pasted in
unchanged - the code never writes a conclusion.
中文：Observations 全部由程式從資料產生，同一份資料重跑結果一樣。
Interpretations 是人寫在 interpretations.md 裡的，程式只負責貼上，不會自己下結論。

Usage (from this directory):
    python3 analyze.py                    # results/full -> RESULTS.md
    python3 analyze.py pilot              # results/pilot -> results/pilot/RESULTS.md
    python3 analyze.py logprobs/full      # -> RESULTS-logprobs.md
    python3 analyze.py hard/full          # -> RESULTS-hard.md (the harder case set)
    python3 analyze.py --compare logprobs/pilot logprobs/pilot-t1.0
                                          # temperature check -> results/logprobs/temperature-check.md
"""

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median, stdev

import margins
from labels import LABELS

HERE = Path(__file__).resolve().parent

# Runs whose report sits at the top of the folder, with a hand-written
# interpretations file. Any other folder gets a RESULTS.md inside itself and
# no interpretations - a pilot is a pipeline check, not something to interpret.
# 中文：只有完整實驗有人寫的 Interpretations。小試驗只是檢查流程，不做推論。
REPORTS = {
    "full": ("RESULTS.md", "interpretations.md"),
    "logprobs/full": ("RESULTS-logprobs.md", "interpretations-logprobs.md"),
    "hard/full": ("RESULTS-hard.md", "interpretations-hard.md"),
    # Positive control: v1 against a deliberately bad prompt, to check the
    # test set can detect a regression at all.
    # 中文：陽性對照，用故意寫爛的 prompt 確認這份考卷抓得到退步。
    "control/full": ("RESULTS-control.md", "interpretations-control.md"),
}

# ---------------------------------------------------------------------------
# 1. Which rows count
# ---------------------------------------------------------------------------
def answered_calls(rows):
    """(version, case_id, repeat) -> the latest row that got an answer.

    API-error rows are left out: that call was never measured. They are still
    counted in the run-health table so they cannot disappear unnoticed.
    中文：API 錯誤的那次等於沒測到，不算進準確率；但會在執行狀況表裡列出來。
    """
    calls = {}
    for r in rows:
        if r["status"] == "ok":
            calls[(r["version"], r["case_id"], r["repeat"])] = r
    return calls


def is_correct(call, parser="strict"):
    """A parse failure has label None, which never equals a gold label."""
    return call[f"label_{parser}"] == call["gold_label"]


# ---------------------------------------------------------------------------
# 2. Accuracy per round and same-version noise
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RoundResult:
    repeat: int
    correct: int
    correct_lenient: int
    measured: int
    parse_failed: int

    @property
    def accuracy(self):
        return self.correct / self.measured if self.measured else None


def round_accuracy(calls, version, case_ids, repeats):
    """One RoundResult per repeat: the r-th answer for every case."""
    results = []
    for rep in range(1, repeats + 1):
        mine = [calls[(version, c, rep)] for c in case_ids if (version, c, rep) in calls]
        results.append(RoundResult(
            repeat=rep,
            correct=sum(is_correct(x) for x in mine),
            correct_lenient=sum(is_correct(x, "lenient") for x in mine),
            measured=len(mine),
            parse_failed=sum(x["label_strict"] is None for x in mine),
        ))
    return results


def cross_round_diffs(acc_a, acc_b):
    """Every (round of b) - (round of a): what a single-run comparison could
    have reported, depending on which two runs you happened to compare.
    中文：「只各跑一次就比較」的話，可能看到的所有差距。"""
    return [b - a for a in acc_a for b in acc_b]


# ---------------------------------------------------------------------------
# 3. Flips (decision 5)
# ---------------------------------------------------------------------------
def correctness_rounds(calls, version, case_ids, repeats):
    """For each repeat: {case_id: answered correctly?}, measured cases only."""
    return [
        {c: is_correct(calls[(version, c, rep)])
         for c in case_ids if (version, c, rep) in calls}
        for rep in range(1, repeats + 1)
    ]


def flip_rates(rounds_a, rounds_b, same_version=False):
    """Average (negative, positive) flip rate over every pairing of rounds.

    negative flip: right in a, wrong in b.  positive flip: wrong in a, right in b.
    With same_version=True this is the noise baseline: how many flips you see
    between two runs of the SAME prompt, where every flip is noise by definition.
    A round is never paired with itself, which would add a fake zero.
    中文：same_version=True 時是噪音基準——同一個 prompt 跑兩次也會有 flip，
    而那些 flip 全部都是噪音。
    """
    negs, poss = [], []
    for i, a in enumerate(rounds_a):
        for j, b in enumerate(rounds_b):
            if same_version and i == j:
                continue
            shared = a.keys() & b.keys()
            if not shared:
                continue
            negs.append(sum(a[c] and not b[c] for c in shared) / len(shared))
            poss.append(sum(b[c] and not a[c] for c in shared) / len(shared))
    if not negs:
        return None, None
    return mean(negs), mean(poss)


FIXED = "fixed"
BROKEN = "broken"
UNSTABLE = "unstable"
STABLE_RIGHT = "stable right"
STABLE_WRONG = "stable wrong"
INCOMPLETE = "incomplete"
DEFAULT_REPEATS = 5


def case_state(k1, k2, n, required=DEFAULT_REPEATS):
    """Decision 5(b). k1, k2 = correct answers out of n for v1 and v2.

    "Mostly right" is at least 80% of answers (4 of 5) and "mostly wrong" at
    most 20% (1 of 5). Anything in between is unstable and is not called a
    flip: 3/5 -> 2/5 is one answer's difference, which noise alone produces.
    中文：3/5 → 2/5 只差一次回答，噪音就做得到，所以不叫 flip，標成不穩定。
    """
    if n < required:
        return INCOMPLETE
    high = math.ceil(0.8 * required)
    low = math.floor(0.2 * required)
    if k1 >= high and k2 <= low:
        return BROKEN
    if k1 <= low and k2 >= high:
        return FIXED
    if k1 >= high and k2 >= high:
        return STABLE_RIGHT
    if k1 <= low and k2 <= low:
        return STABLE_WRONG
    return UNSTABLE


def stability(labels):
    """How many of the answers agree with the most common one.
    A parse failure (None) is an answer too, so five failures agree."""
    return max(Counter(labels).values()) if labels else 0


def paired_difference(p1s, p2s):
    """Mean of per-case (v2 - v1) accuracy and its standard error.

    Pairing by case removes the case-to-case difficulty that both versions
    share (Miller 2024, arXiv 2411.00640). With 30 cases this is an
    approximation and is labelled as one in the report.
    中文：按案例配對，可以扣掉「兩個版本都覺得難」的那部分變異。
    n=30 只能當近似值。
    """
    diffs = [b - a for a, b in zip(p1s, p2s)]
    if len(diffs) < 2:
        return (mean(diffs) if diffs else 0.0), None
    return mean(diffs), stdev(diffs) / math.sqrt(len(diffs))


# ---------------------------------------------------------------------------
# 4. Formatting helpers
# ---------------------------------------------------------------------------
def pct(x):
    return "n/a" if x is None else f"{100 * x:.1f}%"


def pp(x):
    """A difference in percentage points, always signed."""
    return "n/a" if x is None else f"{100 * x:+.1f} pp"


def spread(x):
    """A spread is a size, never a direction, so it carries no sign."""
    return "n/a" if x is None else f"{100 * x:.1f} pp"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |",
             "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def answer_mix(labels):
    """'refund x4, billing x1', with parse failures shown as <unparsed>."""
    counts = Counter("<unparsed>" if x is None else x for x in labels)
    return ", ".join(f"{k} x{v}" for k, v in counts.most_common())


# ---------------------------------------------------------------------------
# 5. Report sections
# ---------------------------------------------------------------------------
class Data:
    """Everything the sections need, computed once."""

    def __init__(self, result_dir):
        self.dir = result_dir
        self.setup = json.loads((result_dir / "setup.json").read_text(encoding="utf-8"))
        self.rows = [json.loads(l) for l in
                     (result_dir / "calls.jsonl").read_text(encoding="utf-8").splitlines()
                     if l.strip()]
        self.calls = answered_calls(self.rows)
        cases_file = self.setup["config"].get("cases_file", "cases.jsonl")
        cases = [json.loads(l) for l in
                 (HERE / cases_file).read_text(encoding="utf-8").splitlines() if l.strip()]
        self.cases = [c for c in cases if c["id"] in self.setup["case_ids"]]
        self.case_ids = [c["id"] for c in self.cases]
        self.versions = self.setup["config"]["versions"]
        self.repeats = self.setup["repeats"]
        self.rounds = {v: round_accuracy(self.calls, v, self.case_ids, self.repeats)
                       for v in self.versions}
        self.correct_rounds = {v: correctness_rounds(self.calls, v, self.case_ids, self.repeats)
                               for v in self.versions}

    def answers(self, version, case_id):
        return [self.calls[(version, case_id, r)]["label_strict"]
                for r in range(1, self.repeats + 1)
                if (version, case_id, r) in self.calls]

    def k_correct(self, version, case_id):
        gold = next(c["label"] for c in self.cases if c["id"] == case_id)
        answers = self.answers(version, case_id)
        return sum(a == gold for a in answers), len(answers)


def section_setup(d):
    cfg = d.setup["config"]
    ok = [r for r in d.rows if r["status"] == "ok"]
    starts = sorted(r["started_at"] for r in d.rows)
    cost = sum((r["usage"]["cost"] or 0) for r in ok)
    label_counts = Counter(c["label"] for c in d.cases)
    return "\n".join([
        "## Setup",
        "",
        f"- Model requested: `{cfg['model']}`; provider pinned to "
        f"`{cfg['provider']['order']}` {cfg['provider'].get('quantizations')}, "
        f"`allow_fallbacks={cfg['provider']['allow_fallbacks']}`",
        f"- temperature {cfg['temperature']}, max_tokens {cfg['max_tokens']}, no seed"
        + (f"; first-token logprobs recorded (top {cfg['top_logprobs']})"
           if cfg.get("logprobs") else ""),
        f"- {len(d.cases)} cases ("
        + ", ".join(f"{label_counts[l]} {l}" for l in LABELS) + "), "
        f"{len(d.versions)} prompt versions, {d.repeats} repeats each",
        f"- Calls answered: {len(ok)} of {len(d.cases) * len(d.versions) * d.repeats} planned; "
        f"API-error rows in the log: {len(d.rows) - len(ok)}",
        f"- Run window (UTC): {starts[0][:19]} to {starts[-1][:19]}" if starts else "- no calls",
        f"- Total cost reported by OpenRouter: ${cost:.6f}",
        f"- Raw data: `{d.dir.relative_to(HERE)}/calls.jsonl`; exact prompts and config: "
        f"`{d.dir.relative_to(HERE)}/setup.json`",
    ])


def section_accuracy(d):
    header = (["version"] + [f"round {r}" for r in range(1, d.repeats + 1)]
              + ["mean", "min", "max", "spread (max-min)", "parse failures", "lenient mean"])
    rows = []
    for v in d.versions:
        rr = d.rounds[v]
        accs = [r.accuracy for r in rr if r.accuracy is not None]
        lenient = [r.correct_lenient / r.measured for r in rr if r.measured]
        rows.append([v] + [f"{r.correct}/{r.measured}" for r in rr] + [
            pct(mean(accs)) if accs else "n/a",
            pct(min(accs)) if accs else "n/a",
            pct(max(accs)) if accs else "n/a",
            spread(max(accs) - min(accs)) if accs else "n/a",
            sum(r.parse_failed for r in rr),
            pct(mean(lenient)) if lenient else "n/a",
        ])
    return "\n".join([
        "### O1. Accuracy per round (strict parsing)",
        "",
        "> 中文：每個版本每一輪答對幾題。spread 是同一個版本 5 輪之間最高減最低，"
        "也就是「什麼都沒改時分數會飄多少」。解析失敗算答錯。",
        "",
        table(header, rows),
    ])


def section_gap(d):
    if len(d.versions) != 2:
        return ""
    v1, v2 = d.versions
    acc = {v: [r.accuracy for r in d.rounds[v] if r.accuracy is not None] for v in d.versions}
    if not acc[v1] or not acc[v2]:
        return "### O2. Version gap\n\nNot enough data."
    gap = mean(acc[v2]) - mean(acc[v1])
    diffs = cross_round_diffs(acc[v1], acc[v2])
    p = {v: [] for v in d.versions}
    for c in d.case_ids:
        ks = {v: d.k_correct(v, c) for v in d.versions}
        if all(n for _, n in ks.values()):
            for v in d.versions:
                p[v].append(ks[v][0] / ks[v][1])
    pmean, se = paired_difference(p[v1], p[v2])
    lines = [
        f"### O2. Version gap compared with same-version noise",
        "",
        "> 中文：兩個版本平均差多少，跟各自 5 輪之間的波動比起來有多大。"
        "「單次比較」那一列是：如果 v1、v2 各只跑一次就拿來比，可能看到的所有結果。",
        "",
        table(["quantity", "value"], [
            [f"mean accuracy {v1}", pct(mean(acc[v1]))],
            [f"mean accuracy {v2}", pct(mean(acc[v2]))],
            [f"mean gap ({v2} - {v1})", pp(gap)],
            [f"same-version spread {v1}", spread(max(acc[v1]) - min(acc[v1]))],
            [f"same-version spread {v2}", spread(max(acc[v2]) - min(acc[v2]))],
            [f"single-run comparisons ({len(diffs)} round pairings): range",
             f"{pp(min(diffs))} to {pp(max(diffs))}"],
            ["single-run comparisons: v2 ahead / tied / behind",
             f"{sum(x > 1e-9 for x in diffs)} / {sum(abs(x) <= 1e-9 for x in diffs)} / "
             f"{sum(x < -1e-9 for x in diffs)}"],
            [f"paired per-case difference (n={len(p[v1])} cases), mean +/- SE",
             f"{pp(pmean)} +/- {'n/a' if se is None else f'{100 * se:.1f} pp'}"],
            ["approx. 95% interval (mean +/- 1.96 SE)",
             "n/a" if se is None else f"{pp(pmean - 1.96 * se)} to {pp(pmean + 1.96 * se)}"],
        ]),
        "",
        "The 95% interval uses a normal approximation on per-case differences "
        f"(arXiv 2411.00640). With this few cases, and per-case accuracies that "
        f"can only take {d.repeats + 1} values, it is a rough guide, not a significance test.",
    ]
    return "\n".join(lines)


def section_flips(d):
    if len(d.versions) != 2:
        return ""
    v1, v2 = d.versions
    cr = d.correct_rounds
    neg, pos = flip_rates(cr[v1], cr[v2])
    base = {v: flip_rates(cr[v], cr[v], same_version=True) for v in d.versions}

    states = {}
    for c in d.cases:
        (k1, n1), (k2, n2) = d.k_correct(v1, c["id"]), d.k_correct(v2, c["id"])
        states[c["id"]] = case_state(k1, k2, min(n1, n2), d.repeats)
    order = (FIXED, BROKEN, UNSTABLE, STABLE_RIGHT, STABLE_WRONG, INCOMPLETE)
    by_label = [[l] + [sum(1 for c in d.cases if c["label"] == l and states[c["id"]] == s)
                       for s in order] for l in LABELS]
    by_label.append(["**all**"] + [sum(1 for s2 in states.values() if s2 == s) for s in order])

    listed = []
    for s in (FIXED, BROKEN, UNSTABLE):
        for c in d.cases:
            if states[c["id"]] == s:
                k1, n1 = d.k_correct(v1, c["id"])
                k2, n2 = d.k_correct(v2, c["id"])
                listed.append([c["id"], s, c["label"], c["difficulty"],
                               f"{k1}/{n1}", f"{k2}/{n2}"])

    return "\n".join([
        "### O3. Flips",
        "",
        "> 中文：negative flip = v1 答對、v2 答錯（被 v2 弄壞）；positive flip = 反過來（被 v2 修好）。"
        "「同版本」那兩列是噪音基準：同一個 prompt 跑兩次也會出現 flip，那些全部都是噪音。",
        "",
        "**(a) Expected flip rate, averaged over every pairing of one round from each side**",
        "",
        table(["comparison", "pairs", "negative flips", "positive flips"], [
            [f"{v1} -> {v2}", len(cr[v1]) * len(cr[v2]), pct(neg), pct(pos)],
            [f"{v1} -> {v1} (noise baseline)", len(cr[v1]) * (len(cr[v1]) - 1),
             pct(base[v1][0]), pct(base[v1][1])],
            [f"{v2} -> {v2} (noise baseline)", len(cr[v2]) * (len(cr[v2]) - 1),
             pct(base[v2][0]), pct(base[v2][1])],
        ]),
        "",
        f"**(b) Per-case state** (mostly right = at least {math.ceil(0.8 * d.repeats)}/{d.repeats} "
        f"correct, mostly wrong = at most {math.floor(0.2 * d.repeats)}/{d.repeats}; "
        "anything else is unstable and is not called a flip)",
        "",
        table(["gold label"] + list(order), by_label),
        "",
        "Cases that are fixed, broken or unstable:" if listed else
        "No case is fixed, broken or unstable.",
        "",
        table(["case", "state", "gold", "difficulty", f"{v1} correct", f"{v2} correct"], listed)
        if listed else "",
    ])


def section_per_case(d):
    rows = []
    for c in d.cases:
        row = [c["id"], c["label"], c["difficulty"]]
        for v in d.versions:
            k, n = d.k_correct(v, c["id"])
            answers = d.answers(v, c["id"])
            row += [f"{k}/{n}", answer_mix(answers), f"{stability(answers)}/{n}"]
        rows.append(row)
    header = ["case", "gold", "difficulty"]
    for v in d.versions:
        header += [f"{v} correct", f"{v} answers", f"{v} agreement"]
    return "\n".join([
        "### O4. Every case",
        "",
        "> 中文：每個案例 5 次各答了什麼。agreement = 5 次裡跟最常見答案一致的次數，"
        "也就是穩定度（不管答案對不對）。",
        "",
        table(header, rows),
    ])


def case_groups(cases):
    """How report tables are split: by `type` when every case has one (the
    hard set), otherwise by `difficulty`. Groups keep their first-seen order.
    中文：困難題組依 type 分組，原本的題組依 difficulty 分組。"""
    field = "type" if cases and all("type" in c for c in cases) else "difficulty"
    return field, list(dict.fromkeys(c[field] for c in cases))


def section_difficulty(d):
    field, groups = case_groups(d.cases)
    rows = []
    for group in groups:
        ids = [c["id"] for c in d.cases if c[field] == group]
        row = [group, len(ids)]
        for v in d.versions:
            ks = [d.k_correct(v, c) for c in ids]
            total = sum(n for _, n in ks)
            row.append(pct(sum(k for k, _ in ks) / total) if total else "n/a")
        rows.append(row)
    return "\n".join([
        f"### O5. Accuracy by {field} (all rounds pooled)",
        "",
        table([field, "cases"] + list(d.versions), rows),
    ])


def section_health(d):
    rows = []
    for v in d.versions:
        mine = [r for r in d.rows if r["version"] == v]
        ok = [r for r in mine if r["status"] == "ok"]
        lat = [r["latency_ms"] for r in ok]
        rows.append([
            v, len(ok), len(mine) - len(ok),
            sum(len(r.get("retry_log") or []) for r in ok),
            dict(Counter(r["finish_reason"] for r in ok)),
            dict(Counter(r["served_provider"] for r in ok)),
            dict(Counter(r["served_model"] for r in ok)),
            f"{mean(r['usage']['prompt_tokens'] or 0 for r in ok):.0f}" if ok else "n/a",
            f"{mean(r['usage']['completion_tokens'] or 0 for r in ok):.1f}" if ok else "n/a",
            f"{median(lat):.0f} / {max(lat)}" if lat else "n/a",
            f"${sum(r['usage']['cost'] or 0 for r in ok):.6f}",
        ])
    return "\n".join([
        "### O6. Run health",
        "",
        "> 中文：確認每次呼叫都是同一個 provider、同一個模型、正常結束。"
        "這裡有任何不一致，上面的數字就不能直接拿來比。",
        "",
        table(["version", "answered", "API errors", "retries", "finish_reason",
               "served provider", "served model", "avg input tokens",
               "avg output tokens", "latency ms median / max", "cost"], rows),
    ])


def build_report(d, interpretations, interpretations_file="interpretations.md"):
    has_logprobs = any(r.get("first_token_logprobs") for r in d.calls.values())
    parts = [
        "# Results: prompt version comparison (comparison A"
        + (", with logprobs)" if has_logprobs else ")"),
        "",
        f"_Observations generated by `analyze.py` on "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}. "
        "Do not edit them by hand; rerun the script. Interpretations and "
        f"limitations come from `{interpretations_file}`._",
        "",
        section_setup(d),
        "",
        "## Observations",
        "",
        "_What the data shows directly, with no inference._",
        "",
        section_accuracy(d), "", section_gap(d), "", section_flips(d), "",
        section_per_case(d), "", section_difficulty(d), "", section_health(d),
        "",
        *([margins.section_margins(d), ""] if has_logprobs and len(d.versions) == 2 else []),
        interpretations.strip() if interpretations else
        "## Interpretations\n\n_(not written yet)_\n\n## Not done / limitations\n\n_(not written yet)_",
        "",
    ]
    return "\n".join(parts)


def _read_rows(folder):
    path = HERE / "results" / folder / "calls.jsonl"
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def compare_temperatures(low, high):
    """Write the temperature check for two folders under results/."""
    results = margins.temperature_check(
        [r for r in _read_rows(low) if r["status"] == "ok"],
        [r for r in _read_rows(high) if r["status"] == "ok"],
    )
    out = (HERE / "results" / low).parent / "temperature-check.md"
    out.write_text(margins.temperature_report(results), encoding="utf-8")
    print(f"wrote {out.relative_to(HERE)}")


def main():
    ap = argparse.ArgumentParser(description="Turn calls.jsonl into a results report.")
    ap.add_argument("folder", nargs="?", default="full",
                    help="folder under results/ (default: full)")
    ap.add_argument("--compare", nargs=2, metavar=("LOW_T", "HIGH_T"),
                    help="two folders under results/ to compare for the temperature check")
    args = ap.parse_args()
    if args.compare:
        compare_temperatures(*args.compare)
        return

    result_dir = HERE / "results" / args.folder
    data = Data(result_dir)
    out_name, notes_name = REPORTS.get(args.folder, (None, None))
    notes = HERE / notes_name if notes_name else None
    interpretations = notes.read_text(encoding="utf-8") if notes and notes.exists() else ""
    out = HERE / out_name if out_name else result_dir / "RESULTS.md"
    out.write_text(build_report(data, interpretations, notes_name or "interpretations.md"),
                   encoding="utf-8")
    print(f"wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
