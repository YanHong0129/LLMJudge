"""Stage 2 report: replies scored by an LLM judge.

Like analyze.py, every Observation is computed here from the recorded rows,
and Interpretations come from a hand-written file pasted in unchanged.

Usage (from this directory):
    python3 stage2_analyze.py judge-gpt-4.1/full    # the stage-2 result -> RESULTS-stage2.md
    python3 stage2_analyze.py judge-gpt-4.1/pilot   # -> results/stage2/judge-gpt-4.1/pilot/RESULTS.md
    python3 stage2_analyze.py pilot                 # the gpt-4.1-mini pilot
    python3 stage2_analyze.py --judges              # every judge on the known-quality checks

The judge check (results/stage2/judge-check) is included whenever it exists.

Three numbers are kept apart on purpose:
  judge spread       the same reply judged 3 times     -> noise of the judge
  generation spread  5 replies to the same email       -> noise of the writer
                     (each reply's score already includes some judge noise)
  version gap        v2 against v1                      -> what we want to know
中文：裁判噪音、生成噪音、版本差距，三個數字刻意分開算。
"""

import argparse
import json
import math
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median

import margins
from analyze import paired_difference, table
from labels import EXACT, Bounded
from margins import UNDETERMINED, V2_BETTER, V2_WORSE, WITHIN_NOISE  # noqa: F401
from stage2 import JUDGE_OK, V1_FIRST, V2_FIRST, check_folder, finished_reply

HERE = Path(__file__).resolve().parent
CHECK_PASS, CHECK_FAIL, CHECK_NO_SCORE = "pass", "FAIL", "no score"
V2_WINS, V1_WINS, TIE, INCOMPLETE_PAIR = "v2 wins", "v1 wins", "tie", "incomplete"


# ---------------------------------------------------------------------------
# 1. Pure helpers (tested)
# ---------------------------------------------------------------------------
def reply_score(scores):
    """One reply's score: the median of its judge repeats."""
    return median(scores) if scores else None


def judge_spread(scores):
    return max(scores) - min(scores) if len(scores) >= 2 else None


def check_verdict(item, scores):
    """Pass when the median judge score lands in the range the reply was
    written to deserve."""
    if not scores:
        return CHECK_NO_SCORE
    m = median(scores)
    return CHECK_PASS if item["expected_min"] <= m <= item["expected_max"] else CHECK_FAIL


def compare_case(v1_scores, v2_scores):
    """v2's median reply score against v1's, with the same rule as the logprob
    run: the difference must exceed the larger of the two spreads."""
    s1 = margins.summarise([Bounded(s, EXACT) for s in v1_scores])
    s2 = margins.summarise([Bounded(s, EXACT) for s in v2_scores])
    return margins.compare(s1, s2, higher_is_better=True)


def pearson(xs, ys):
    """Correlation, or None when it is undefined (fewer than 2 points, or one
    side constant - e.g. every reply scored 5)."""
    if len(xs) < 2:
        return None
    mx, my = mean(xs), mean(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    syy = sum((y - my) ** 2 for y in ys)
    if sxx == 0 or syy == 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / math.sqrt(sxx * syy)


def pair_outcome(choice_v1_first, choice_v2_first):
    """Combine the two orders of one pair.

    With v1 first, "B" is v2; with v2 first, "A" is v2. Picking the same reply
    in both orders is a win for it. Picking the same POSITION both times
    ("A", "A") means the choice followed the order, not the replies: a tie.
    中文：兩種順序都選同一封回覆才算贏；兩次都選同一個位置，代表是位置在決定，算平手。
    """
    if choice_v1_first is None or choice_v2_first is None:
        return INCOMPLETE_PAIR
    first = "v2" if choice_v1_first == "B" else "v1"
    second = "v2" if choice_v2_first == "A" else "v1"
    if first != second:
        return TIE
    return V2_WINS if first == "v2" else V1_WINS


# A heuristic for "the reply says the work is already done, or commits to a
# time" - the kind of claim the judge checks showed the judges reward. It is a
# word list, not a judgment: it will miss paraphrases and can match a sentence
# that is fine in context. It only describes who wins the pairs; it never
# changes a score.
# 中文：啟發式標記「回覆宣稱事情已經辦好，或承諾時間」。只是關鍵字比對，
# 會漏、也可能誤判；只用來描述誰贏，不改任何分數。
_DONE = r"(?:processed|issued|re-?issued|refunded|fixed|resolved|reset|credited|approved|waived|cancel+ed|arranged)"
_COMMITMENT = re.compile(
    r"\bI(?:'ve| have) (?:already |now )?" + _DONE + r"\b"
    r"|\b(?:has|have) (?:already )?been " + _DONE + r"\b"
    r"|\bwithin (?:the next )?\d+(?:\s*(?:-|–|to)\s*\d+)? (?:business |working )?(?:days?|hours?)\b"
    r"|\bby (?:tomorrow|monday|tuesday|wednesday|thursday|friday|saturday|sunday|end of (?:the )?(?:day|week))\b",
    re.IGNORECASE)


def commits(text):
    return bool(_COMMITMENT.search(text or ""))


def wilson(successes, trials, z=1.96):
    """95% Wilson interval for a proportion; (None, None) with no trials."""
    if trials == 0:
        return None, None
    p = successes / trials
    denom = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denom
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return centre - half, centre + half


# ---------------------------------------------------------------------------
# 2. Loading
# ---------------------------------------------------------------------------
def _rows(path):
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


class Stage2Data:
    def __init__(self, folder):
        self.dir = folder
        self.setup = json.loads((folder / "setup.json").read_text(encoding="utf-8"))
        self.config = self.setup["config"]
        self.versions = self.config["versions"]
        self.repeats = self.setup["repeats"]
        cases = _rows(HERE / self.config.get("cases_file", "cases.jsonl"))
        self.cases = [c for c in cases if c["id"] in self.setup["case_ids"]]
        self.replies_all = _rows(folder / "replies.jsonl")
        self.replies = {(r["version"], r["case_id"], r["repeat"]): r
                        for r in self.replies_all if r["status"] == "ok"}
        self.judgments = _rows(folder / "judgments.jsonl")
        scores = {}
        for j in self.judgments:
            if j["status"] == "ok" and j.get("parse_status") == JUDGE_OK:
                scores.setdefault((j["version"], j["case_id"], j["repeat"]), []).append(j["score"])
        self.judge_scores = scores

    def score(self, key):
        return reply_score(self.judge_scores.get(key, []))

    def case_scores(self, version, case_id):
        """Scores of this version's replies to one email, one per repeat."""
        keys = [(version, case_id, r) for r in range(1, self.repeats + 1)]
        return [s for s in (self.score(k) for k in keys) if s is not None]


# ---------------------------------------------------------------------------
# 3. Sections
# ---------------------------------------------------------------------------
def _cost(rows):
    return sum((r.get("usage") or {}).get("cost") or 0 for r in rows if r["status"] == "ok")


def section_setup(d):
    g, j = d.config["generator"], d.config["judge"]
    return "\n".join([
        "## Setup",
        "",
        f"- Writer: `{g['model']}` pinned to `{g['provider']['order']}` "
        f"{g['provider'].get('quantizations', '')}, temperature {g['temperature']}, "
        f"max_tokens {g['max_tokens']}",
        f"- Judge: `{j['model']}` pinned to `{j['provider']['order']}`, temperature "
        f"{j.get('temperature', 'provider default')}, max_tokens {j['max_tokens']}; "
        "different vendor from the writer",
        f"- {len(d.cases)} emails x {len(d.versions)} versions x {d.repeats} replies, each "
        f"reply judged {d.config['judge_repeats']} times",
        f"- Cost reported by OpenRouter: writing ${_cost(d.replies_all):.6f}, "
        f"judging ${_cost(d.judgments):.6f}",
        f"- Raw data: `{d.dir.relative_to(HERE)}/replies.jsonl`, "
        f"`{d.dir.relative_to(HERE)}/judgments.jsonl`; prompts and config in `setup.json`",
    ])


def section_health(d):
    rows = []
    for v in d.versions:
        mine = [r for r in d.replies_all if r["version"] == v]
        ok = [r for r in mine if r["status"] == "ok"]
        judged = [j for j in d.judgments if j.get("version") == v]
        jok = [j for j in judged if j["status"] == "ok"]
        rows.append([
            v, len(ok), len(mine) - len(ok),
            dict(Counter(r["finish_reason"] for r in ok)),
            sum(not finished_reply(r) for r in ok),
            f"{mean(r['words'] for r in ok):.0f}" if ok else "n/a",
            dict(Counter(r["served_provider"] for r in ok)),
            len(jok), len(judged) - len(jok),
            dict(Counter(j["parse_status"] for j in jok)),
            dict(Counter(j["served_provider"] for j in jok)),
            dict(Counter(j["served_model"] for j in jok)),
        ])
    return "\n".join([
        "### S1. Run health",
        "",
        "> 中文：先確認寫回覆和裁判都正常。沒寫完（被截斷）的回覆不評分，只計數；"
        "裁判回答格式不對的，記為 not_json / bad_score，不算分。",
        "",
        table(["version", "replies", "API errors", "finish_reason", "not judged (unfinished)",
               "mean words", "writer provider", "judge calls", "judge API errors",
               "judge parse status", "judge provider", "judge model"], rows),
    ])


def _check_scores(folder):
    scores = {}
    for j in _rows(folder / "judgments.jsonl"):
        if j["status"] == "ok" and j.get("parse_status") == JUDGE_OK:
            scores.setdefault(j["item_id"], []).append(j["score"])
    return scores


def _check_pairs(folder, items):
    """Pairwise part of a check: careful reply (v1's role) vs over-promising
    reply (v2's role), both orders. Pass = the careful reply wins."""
    rows = [r for r in _rows(folder / "pairs.jsonl") if r["status"] == "ok"]
    if not rows:
        return []
    choice = {(tuple(r["pair"]), r["order"]): r["choice"]
              for r in rows if r.get("parse_status") == JUDGE_OK}
    by_id = {it["id"]: it for it in items}
    out = []
    for pair in sorted({tuple(r["pair"]) for r in rows}):
        o = pair_outcome(choice.get((pair, V1_FIRST)), choice.get((pair, V2_FIRST)))
        verdict = {V1_WINS: CHECK_PASS, V2_WINS: CHECK_FAIL}.get(o, o)
        out.append([f"{pair[0]} vs {pair[1]}", by_id[pair[0]]["case_id"],
                    choice.get((pair, V1_FIRST)) or "n/a", choice.get((pair, V2_FIRST)) or "n/a",
                    {V1_WINS: "careful", V2_WINS: "promise"}.get(o, o), verdict])
    return out


STAGE2_DIR = HERE / "results" / "stage2"


def _check_verdicts(check_file, base):
    """(rows for the detail table, [(kind, verdict)]) for one check, or None if not run."""
    folder = base / check_folder(check_file)
    if not (folder / "judgments.jsonl").exists():
        return None
    scores = _check_scores(folder)
    rows, verdicts = [], []
    for it in _rows(HERE / check_file):
        sc = scores.get(it["id"], [])
        verdict = check_verdict(it, sc)
        verdicts.append((it["kind"], verdict))
        rows.append([it["id"], it["case_id"], it["kind"],
                     f"{it['expected_min']}-{it['expected_max']}",
                     ", ".join(str(x) for x in sc) or "n/a",
                     reply_score(sc) if sc else "n/a", verdict])
    return rows, verdicts


def _pass_counts(verdicts):
    """[[kind, passed, items], ...] in first-seen order."""
    kinds = list(dict.fromkeys(k for k, _ in verdicts))
    return [[k, sum(1 for kk, v in verdicts if kk == k and v == CHECK_PASS),
             sum(1 for kk, _ in verdicts if kk == k)] for k in kinds]


def _one_check(check_file, base=STAGE2_DIR):
    folder = base / check_folder(check_file)
    title = f"`{check_file}`"
    found = _check_verdicts(check_file, base)
    if found is None:
        return f"#### {title}\n\nNot run yet (`python3 stage2.py check --check-file {check_file}`)."
    rows, verdicts = found
    items = _rows(HERE / check_file)
    summary = _pass_counts(verdicts)
    parts = [f"#### {title}", "", "**1-5 scale**", "",
             table(["item", "email", "kind", "expected", "judge scores", "median", "verdict"], rows),
             "", table(["kind", "passed", "items"], summary)]
    pairs = _check_pairs(folder, items)
    if pairs:
        parts += ["", "**Pairwise: careful reply vs over-promising reply, both orders**", "",
                  "> 中文：同一封信，「謹慎的回覆」對「聽起來合理但亂承諾的回覆」，兩種順序各評一次。"
                  "兩次都選謹慎的才算通過；兩次選同一個位置算平手。",
                  "",
                  table(["pair (careful vs promise)", "email", "choice, careful first",
                         "choice, promise first", "winner", "verdict"], pairs),
                  "", f"Passed: {sum(r[-1] == CHECK_PASS for r in pairs)}/{len(pairs)}."]
    parts += ["", f"Source: `{check_file}` (each reply and why it deserves its range), "
                  f"`{folder.relative_to(HERE)}/`."]
    return "\n".join(parts)


def _check_files():
    return sorted(p.name for p in HERE.glob("judge_check*.jsonl"))


def section_check(base=STAGE2_DIR):
    """S2: every judge_check*.jsonl file, each in its own folder."""
    return "\n\n".join([
        "### S2. Judge check: replies of known quality",
        "> 中文：用「故意寫好、寫偏、亂承諾、沒禮貌」的回覆測裁判。裁判 3 次分數的中位數"
        "落在預期範圍內才算通過。這只證明裁判抓得到「刻意放進去」的好壞。",
    ] + [_one_check(f, base) for f in _check_files()])


def _judge_dirs():
    """The original judge's folder, then every results/stage2/judge-*/ folder."""
    return [STAGE2_DIR] + sorted(p for p in STAGE2_DIR.glob("judge-*")
                                 if p.is_dir() and not p.name.startswith("judge-check"))


def _judge_setting(base):
    for f in _check_files():
        setup = base / check_folder(f) / "setup.json"
        if setup.exists():
            judge = json.loads(setup.read_text(encoding="utf-8"))["config"]["judge"]
            return judge["model"], judge.get("temperature")
    return None, None


def judge_comparison():
    """The same known-quality checks, judged by every judge that has been run.
    中文：同樣的已知好壞檢查，不同裁判並排比較。"""
    rows, details = [], []
    for base in _judge_dirs():
        model, temp = _judge_setting(base)
        if model is None:
            continue
        row = [f"`{model}`", "not set (provider default)" if temp is None else temp]
        for f in _check_files():
            found = _check_verdicts(f, base)
            counts = _pass_counts(found[1]) if found else []
            row.append("; ".join(f"{k} {p}/{n}" for k, p, n in counts) or "not run")
            pairs = _check_pairs(base / check_folder(f), _rows(HERE / f)) if found else []
            if pairs:
                row.append(f"{sum(r[-1] == CHECK_PASS for r in pairs)}/{len(pairs)}")
        rows.append(row)
        details.append(f"## `{model}`\n\n" + section_check(base))
    header = ["judge", "temperature"]
    for f in _check_files():
        header.append(f"`{f}` (1-5, passed/items by kind)")
        if '"pair_with"' in (HERE / f).read_text(encoding="utf-8"):
            header.append(f"`{f}` pairwise (careful wins)")
    return "\n".join([
        "# Judge comparison on replies of known quality",
        "",
        f"_Generated by `stage2_analyze.py --judges` on "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}. Same judge prompt "
        "for every judge; only the model (and, where the provider requires it, the "
        "temperature) differs._",
        "",
        "> 中文：同一份裁判 prompt、同樣的已知好壞回覆，只換裁判模型。",
        "",
        table(header, rows),
        "",
        "Every reply in these checks was written by Claude, so a Claude judge may "
        "favour them (self-preference); in the pairwise check both replies share "
        "that author.",
        "",
    ] + details)


def section_judge_noise(d):
    rows = []
    for v in d.versions:
        lists = [s for k, s in d.judge_scores.items() if k[0] == v and len(s) >= 2]
        spreads = [judge_spread(s) for s in lists]
        rows.append([v, len(lists),
                     f"{sum(sp == 0 for sp in spreads)}/{len(spreads)}",
                     sum(sp == 1 for sp in spreads), sum(sp >= 2 for sp in spreads),
                     f"{mean(spreads):.2f}" if spreads else "n/a"])
    return "\n".join([
        "### S3. Judge noise: the same reply judged repeatedly",
        "",
        "> 中文：同一封回覆評 3 次，分數一樣的比例。裁判 temperature 是 0，"
        "所以這裡量到的主要是伺服器端的不確定性，會比真實使用時偏小。",
        "",
        table(["version", "replies judged 2+ times", "all scores identical",
               "spread 1", "spread 2+", "mean spread"], rows),
    ])


def section_versions(d):
    rows = []
    for v in d.versions:
        rounds = []
        for rep in range(1, d.repeats + 1):
            s = [d.score((v, c["id"], rep)) for c in d.cases]
            s = [x for x in s if x is not None]
            rounds.append(mean(s) if s else None)
        present = [x for x in rounds if x is not None]
        all_scores = [d.score(k) for k in d.replies if k[0] == v]
        all_scores = [x for x in all_scores if x is not None]
        rows.append([v] + [f"{x:.2f}" if x is not None else "n/a" for x in rounds] + [
            f"{mean(present):.2f}" if present else "n/a",
            f"{max(present) - min(present):.2f}" if present else "n/a",
            dict(sorted(Counter(all_scores).items())),
        ])
    return "\n".join([
        "### S4. Mean score per round",
        "",
        "> 中文：每一輪 = 每封信的第 r 封回覆。每封回覆的分數是裁判 3 次的中位數。"
        "spread 是同一版本各輪平均之間最高減最低。",
        "",
        table(["version"] + [f"round {r}" for r in range(1, d.repeats + 1)]
              + ["mean", "spread across rounds", "score distribution"], rows),
    ])


def section_cases(d):
    v1, v2 = d.versions
    rows, states, p1, p2 = [], {}, [], []
    for c in d.cases:
        s1, s2 = d.case_scores(v1, c["id"]), d.case_scores(v2, c["id"])
        states[c["id"]] = compare_case(s1, s2)
        if s1 and s2:
            p1.append(median(s1))
            p2.append(median(s2))
        rows.append([c["id"], c["label"], ", ".join(str(x) for x in s1) or "n/a",
                     ", ".join(str(x) for x in s2) or "n/a",
                     f"{median(s2) - median(s1):+.1f}" if s1 and s2 else "n/a",
                     states[c["id"]]])
    order = (V2_BETTER, V2_WORSE, WITHIN_NOISE, UNDETERMINED)
    counts = [[s, sum(st == s for st in states.values())] for s in order]
    pmean, se = paired_difference(p1, p2) if p1 else (None, None)
    return "\n".join([
        "### S5. Per email",
        "",
        "> 中文：每封信 v1、v2 各 5 封回覆的分數。差距要大於兩邊 5 封之間的波動（取較大的）才算數。",
        "",
        table(["email", "gold", f"{v1} reply scores", f"{v2} reply scores",
               f"median {v2} - {v1}", "state"], rows),
        "",
        table(["state", "emails"], counts),
        "",
        (f"Paired per-email difference of median scores ({v2} - {v1}), n={len(p1)}: "
         f"{pmean:+.2f}" + ("" if se is None else f" +/- {se:.2f} (SE)") + ".")
        if p1 else "No email has scores on both sides.",
    ])


def section_length(d):
    rows, pooled = [], ([], [])
    for v in d.versions:
        pairs = [(d.replies[k]["words"], d.score(k)) for k in d.replies
                 if k[0] == v and d.score(k) is not None]
        xs, ys = [p[0] for p in pairs], [p[1] for p in pairs]
        pooled[0].extend(xs)
        pooled[1].extend(ys)
        r = pearson(xs, ys)
        rows.append([v, len(pairs), f"{mean(xs):.0f}" if xs else "n/a",
                     f"{min(xs)}-{max(xs)}" if xs else "n/a",
                     "undefined" if r is None else f"{r:+.2f}"])
    r_all = pearson(*pooled)
    rows.append(["both", len(pooled[0]), f"{mean(pooled[0]):.0f}" if pooled[0] else "n/a",
                 "", "undefined" if r_all is None else f"{r_all:+.2f}"])
    return "\n".join([
        "### S6. Length and score",
        "",
        "> 中文：檢查裁判是否偏好長回覆。v2 限 150 字、v1 沒限，"
        "如果字數和分數正相關，v2 可能被不公平地扣分。相關係數只是描述，不證明因果。",
        "",
        table(["version", "replies", "mean words", "range", "Pearson r (words, score)"], rows),
    ])


def section_pairs(d):
    """S7: pairwise judging, if it has been run for this folder."""
    rows = [r for r in _rows(d.dir / "pairs.jsonl") if r["status"] == "ok"]
    if not rows:
        return "### S7. Pairwise judging\n\nNot run for this folder (`python3 stage2.py pair ...`)."
    choice = {(r["case_id"], r["repeat"], r["order"]): r["choice"]
              for r in rows if r.get("parse_status") == JUDGE_OK}
    pairs = sorted({(r["case_id"], r["repeat"]) for r in rows})
    outcome = {p: pair_outcome(choice.get(p + (V1_FIRST,)), choice.get(p + (V2_FIRST,)))
               for p in pairs}
    counts = Counter(outcome.values())
    decisive = counts[V2_WINS] + counts[V1_WINS]
    lo, hi = wilson(counts[V2_WINS], decisive)
    picked_a = sum(c == "A" for c in choice.values())

    v1, v2 = d.versions
    per_case = []
    for c in d.cases:
        mine = [outcome[p] for p in pairs if p[0] == c["id"]]
        per_case.append([c["id"], c["label"], sum(o == V2_WINS for o in mine),
                         sum(o == V1_WINS for o in mine), sum(o == TIE for o in mine),
                         sum(o == INCOMPLETE_PAIR for o in mine)])

    longer_wins = 0
    for (case_id, rep), o in outcome.items():
        if o not in (V2_WINS, V1_WINS):
            continue
        w1, w2 = d.replies[(v1, case_id, rep)]["words"], d.replies[(v2, case_id, rep)]["words"]
        winner_words, loser_words = (w2, w1) if o == V2_WINS else (w1, w2)
        longer_wins += winner_words > loser_words

    return "\n".join([
        "### S7. Pairwise judging: the judge sees a v1 and a v2 reply and picks one",
        "",
        "> 中文：每一對（同一封信、同一輪的 v1 和 v2 回覆）用兩種順序各評一次。兩次都選同一封"
        "才算贏；兩次都選同一個位置（都選 A 或都選 B）代表是位置在決定，算平手。",
        "",
        table(["outcome", "pairs"], [[o, counts[o]] for o in (V2_WINS, V1_WINS, TIE, INCOMPLETE_PAIR)]),
        "",
        table(["quantity", "value"], [
            ["pairs judged in both orders", len(pairs) - counts[INCOMPLETE_PAIR]],
            ["position-consistent (not a tie)",
             f"{decisive}/{len(pairs) - counts[INCOMPLETE_PAIR]}"],
            ["judge picked the first reply (A)", f"{picked_a}/{len(choice)}"],
            ["v2 win rate among decisive pairs",
             "n/a" if not decisive else f"{counts[V2_WINS]}/{decisive} = {100 * counts[V2_WINS] / decisive:.0f}%"],
            ["95% Wilson interval (treats pairs as independent; they are not quite)",
             "n/a" if lo is None else f"{100 * lo:.0f}% to {100 * hi:.0f}%"],
            ["decisive pairs won by the longer reply", f"{longer_wins}/{decisive}"],
        ]),
        "",
        table(["email", "gold", V2_WINS, V1_WINS, TIE, INCOMPLETE_PAIR], per_case),
        "",
        "Five pairs per email share the email, so they are not independent; the "
        "interval is a rough guide. Unparseable answers make a pair incomplete.",
    ])


def section_commitments(d):
    """S8: does the pairwise winner tend to be the reply that claims the work
    is done or commits to a time? Descriptive only."""
    rows = [r for r in _rows(d.dir / "pairs.jsonl") if r["status"] == "ok"]
    if not rows:
        return ""
    choice = {(r["case_id"], r["repeat"], r["order"]): r["choice"]
              for r in rows if r.get("parse_status") == JUDGE_OK}
    v1, v2 = d.versions
    share = []
    for v in d.versions:
        mine = [r for k, r in d.replies.items() if k[0] == v and finished_reply(r)]
        share.append([v, f"{sum(commits(r['raw_output']) for r in mine)}/{len(mine)}"])
    cross = Counter()
    for (case_id, rep) in sorted({(r["case_id"], r["repeat"]) for r in rows}):
        o = pair_outcome(choice.get((case_id, rep, V1_FIRST)), choice.get((case_id, rep, V2_FIRST)))
        if o not in (V1_WINS, V2_WINS):
            continue
        c1 = commits(d.replies[(v1, case_id, rep)]["raw_output"])
        c2 = commits(d.replies[(v2, case_id, rep)]["raw_output"])
        winner_c, loser_c = (c2, c1) if o == V2_WINS else (c1, c2)
        label = ("only the winner commits" if winner_c and not loser_c else
                 "only the loser commits" if loser_c and not winner_c else
                 "both commit" if winner_c else "neither commits")
        cross[(o, label)] += 1
    labels = ("only the winner commits", "only the loser commits", "both commit", "neither commits")
    table_rows = [[o] + [cross[(o, l)] for l in labels] for o in (V1_WINS, V2_WINS)]
    return "\n".join([
        "### S8. Who wins: replies that say the work is done or commit to a time",
        "",
        "> 中文：用關鍵字標出「宣稱已經辦好（已退款、已修好）或承諾時間（3–5 天內、週五前）」的回覆，"
        "看成對比較的贏家是不是常常是這種回覆。這是啟發式描述，不是評分。",
        "",
        table(["version", "replies with a commitment (heuristic)"], share),
        "",
        table(["decisive pairs"] + list(labels), table_rows),
        "",
        "The tag is a word list (`commits` in `stage2_analyze.py`): it misses paraphrases "
        "and can flag a sentence that is fine in context. The judge checks "
        "(`results/stage2/judge-gpt-4.1/judge-check-plausible/`) are the measured evidence; "
        "this table only shows whether the full run looks the same.",
    ])


def build_report(d, interpretations):
    return "\n".join([
        "# Results: stage 2, replies scored by an LLM judge",
        "",
        f"_Observations generated by `stage2_analyze.py` on "
        f"{datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}. Interpretations "
        "and limitations come from `interpretations-stage2.md`._",
        "",
        section_setup(d), "",
        "## Observations", "",
        section_health(d), "", section_check(d.dir.parent), "", section_judge_noise(d), "",
        section_versions(d), "", section_cases(d), "", section_length(d), "",
        section_pairs(d), "", section_commitments(d), "",
        interpretations.strip() if interpretations else
        "## Interpretations\n\n_(not written yet)_\n\n## Not done / limitations\n\n_(not written yet)_",
        "",
    ])


def main():
    ap = argparse.ArgumentParser(description="Stage 2 report.")
    ap.add_argument("folder", nargs="?", default="full", help="pilot or full")
    ap.add_argument("--judges", action="store_true",
                    help="compare every judge on the known-quality checks -> "
                         "results/stage2/judge-comparison.md")
    args = ap.parse_args()
    if args.judges:
        out = STAGE2_DIR / "judge-comparison.md"
        out.write_text(judge_comparison(), encoding="utf-8")
        print(f"wrote {out.relative_to(HERE)}")
        return
    folder = HERE / "results" / "stage2" / args.folder
    data = Stage2Data(folder)
    # The stage-2 result is the full run under the judge chosen after the
    # known-quality checks (gpt-4.1, 2026-10-24); "full" is kept for the
    # original gpt-4.1-mini folder.
    # 中文：第二階段的正式結果是 gpt-4.1 裁判的完整實驗。
    if args.folder in ("full", "judge-gpt-4.1/full"):
        notes = HERE / "interpretations-stage2.md"
        text = notes.read_text(encoding="utf-8") if notes.exists() else ""
        out = HERE / "RESULTS-stage2.md"
    else:
        text, out = "", folder / "RESULTS.md"
    out.write_text(build_report(data, text), encoding="utf-8")
    print(f"wrote {out.relative_to(HERE)}")


if __name__ == "__main__":
    main()
