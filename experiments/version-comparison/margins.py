"""The logprob part of the report: how close each version is to answering wrong.

Accuracy hit the ceiling in the first run - both versions 300/300 - so it
cannot rank them. Two scores keep moving after accuracy has stopped:

  P(wrong)  primary.   log10 P(first token is not the gold label), from the
                       gold label's own logprob. Lower is better.
  margin    secondary. log P(gold) - log P(best wrong label), in nats. Higher is
                       better. Often only a bound, because wrong labels rarely
                       make the top 20 (pilot, 2026-10-23).

Neither is an accuracy. -6 and -7 both mean "practically never wrong" on these
cases; the scores say how much room is left, not how often it goes wrong.
中文：準確率卡在天花板，這兩個分數還會動，表示「離答錯還有多遠」。
主分數是 P(wrong)，越低越好；margin 是第二個數字，越高越好。
兩者都不是準確率。
"""

from dataclasses import dataclass
from statistics import median

from labels import EXACT, LP_MISMATCH, LP_MISSING, LP_OK, label_logprobs, logprobs_status
from labels import margin as label_margin
from labels import p_wrong as label_p_wrong

V2_BETTER = "v2 better"
V2_WORSE = "v2 worse"
WITHIN_NOISE = "within noise"
UNDETERMINED = "undetermined"


# ---------------------------------------------------------------------------
# 1. One call
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Scores:
    status: str          # LP_OK, LP_MISSING or LP_MISMATCH
    p_wrong: object      # Bounded or None
    margin: object       # Bounded or None


def call_scores(row):
    """Check the row first; only a row whose logprobs match its answer is scored."""
    lp = row.get("first_token_logprobs")
    status = logprobs_status(lp, row.get("raw_output"))
    if status != LP_OK:
        return Scores(status, None, None)
    label_lps, floor = label_logprobs(lp["top"])
    gold = row["gold_label"]
    return Scores(status, label_p_wrong(label_lps, gold, floor),
                  label_margin(label_lps, gold, floor))


# ---------------------------------------------------------------------------
# 2. One case: summarise the repeats, compare the versions
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Summary:
    n: int            # calls with a usable value
    median: float
    spread: float     # max - min: how much the SAME prompt moved between calls
    n_bounded: int    # values that are only a bound


def summarise(values):
    """values: Bounded scores of one version on one case. None if empty."""
    values = [v for v in values if v is not None]
    if not values:
        return None
    nums = [v.value for v in values]
    return Summary(n=len(values), median=median(nums), spread=max(nums) - min(nums),
                   n_bounded=sum(v.bound != EXACT for v in values))


def compare(s1, s2, higher_is_better):
    """v2 against v1 on one case.

    Undetermined when either side is missing or contains a bound: "at least
    24.69" against "at least 23.72" has no answer. Otherwise the difference
    must be larger than the larger same-version spread - the rule of
    effective_deadbands in app/regression.py.
    中文：只要有一邊是上下限就比不出來。否則差距要大於兩邊波動中較大的那個。
    """
    if s1 is None or s2 is None or s1.n_bounded or s2.n_bounded:
        return UNDETERMINED
    diff = s2.median - s1.median
    if not higher_is_better:
        diff = -diff
    noise = max(s1.spread, s2.spread)
    if diff > noise:
        return V2_BETTER
    if diff < -noise:
        return V2_WORSE
    return WITHIN_NOISE


def same_top_lists(rows):
    """True when every call returned exactly the same top-20 list.

    The first token's distribution does not depend on sampling, so in a fully
    deterministic system every call would return the same list. Any difference
    comes from the serving system itself (batching, GPU arithmetic order) -
    the effect arXiv 2408.04667 describes.
    中文：第一個 token 的分布跟抽樣無關。如果每次回傳的前 20 名不一樣，
    那是伺服器端的數值不確定性造成的。
    """
    tops = [r["first_token_logprobs"]["top"] for r in rows if r.get("first_token_logprobs")]
    return len(tops) > 0 and all(t == tops[0] for t in tops)


# ---------------------------------------------------------------------------
# 3. Temperature check (logprob decision 5)
# ---------------------------------------------------------------------------
def temperature_check(rows_low, rows_high):
    """Pair calls made at two temperatures and compare their margins.

    If the provider applies temperature before reporting logprobs, every
    logprob is divided by T, so margin(T_high) / margin(T_low) = T_low / T_high
    (0.7 for 0.7 vs 1.0). If it reports the raw distribution, the ratio is 1.
    Rows that fail the logprob check are skipped.
    中文：如果回傳的是套用 temperature 之後的機率，margin 比例會是 T_low/T_high；
    如果是原始機率，比例是 1。沒通過逐筆檢查的資料不算。
    """
    high = {(r["version"], r["case_id"], r["repeat"]): r for r in rows_high}
    results = []
    for r in rows_low:
        other = high.get((r["version"], r["case_id"], r["repeat"]))
        if other is None:
            continue
        m_low, m_high = call_scores(r).margin, call_scores(other).margin
        if m_low is None or m_high is None or m_low.value == 0:
            continue
        t_low, t_high = r["request"]["temperature"], other["request"]["temperature"]
        results.append({
            "version": r["version"], "case_id": r["case_id"],
            "t_low": t_low, "t_high": t_high,
            "margin_low": m_low.value, "margin_high": m_high.value,
            "bounded": m_low.bound != EXACT or m_high.bound != EXACT,
            "ratio": m_high.value / m_low.value,
            "ratio_if_scaled": t_low / t_high,
        })
    return results


def temperature_report(results):
    from analyze import table  # imported here: analyze imports this module
    rows = [[r["version"], r["case_id"], f"{r['margin_low']:.3f}", f"{r['margin_high']:.3f}",
             "yes" if r["bounded"] else "no", f"{r['ratio']:.3f}",
             f"{r['ratio_if_scaled']:.3f}"] for r in results]
    t_low = results[0]["t_low"] if results else "?"
    t_high = results[0]["t_high"] if results else "?"
    return "\n".join([
        "# Temperature check: are logprobs reported before or after temperature?",
        "",
        f"Same calls at T={t_low} and T={t_high}. If the ratio is about 1, the "
        "provider reports the model's raw distribution and the scores do not depend "
        f"on temperature. If it is about {t_low}/{t_high}, temperature is applied first. "
        "A bounded margin (gold minus the 20th token) scales the same way, so it "
        "still answers this question.",
        "",
        "> 中文：比例接近 1 → 回傳的是原始機率，分數跟 temperature 無關；"
        "接近 T_low/T_high → 先套用了 temperature。",
        "",
        table(["version", "case", f"margin T={t_low}", f"margin T={t_high}", "bounded",
               "ratio", "ratio if temperature applied"], rows),
        "",
    ])


# ---------------------------------------------------------------------------
# 4. Report section
# ---------------------------------------------------------------------------
def _fmt(s, digits):
    if s is None:
        return "n/a"
    bound = f", {s.n_bounded} bounded" if s.n_bounded else ""
    return f"{s.median:.{digits}f} (spread {s.spread:.{digits}f}{bound})"


def section_margins(d):
    """Observations O7-O9 for a run that recorded logprobs."""
    from analyze import case_groups, paired_difference, table  # see temperature_report

    v1, v2 = d.versions
    rows_for = {(v, c): [d.calls[(v, c, r)] for r in range(1, d.repeats + 1)
                         if (v, c, r) in d.calls]
                for v in d.versions for c in d.case_ids}
    scores = {k: [call_scores(r) for r in rs] for k, rs in rows_for.items()}
    pw = {k: summarise([s.p_wrong for s in ss]) for k, ss in scores.items()}
    mg = {k: summarise([s.margin for s in ss]) for k, ss in scores.items()}

    # O7: the per-row check and one line per version
    overview = []
    for v in d.versions:
        mine = [s for c in d.case_ids for s in scores[(v, c)]]
        usable = [pw[(v, c)] for c in d.case_ids if pw[(v, c)]]
        overview.append([
            v, len(mine),
            sum(s.status == LP_OK for s in mine),
            sum(s.status == LP_MISSING for s in mine),
            sum(s.status == LP_MISMATCH for s in mine),
            f"{median(s.median for s in usable):.2f}" if usable else "n/a",
            f"{max(s.median for s in usable):.2f}" if usable else "n/a",
            f"{max(s.spread for s in usable):.3f}" if usable else "n/a",
            sum(s.n_bounded for s in usable),
            f"{sum(same_top_lists(rows_for[(v, c)]) for c in d.case_ids)}/{len(d.case_ids)}",
        ])

    # O8: every case, both scores
    per_case, states, p1, p2 = [], {}, [], []
    for c in d.cases:
        k1, k2 = (v1, c["id"]), (v2, c["id"])
        states[c["id"]] = compare(pw[k1], pw[k2], higher_is_better=False)
        if states[c["id"]] != UNDETERMINED:
            p1.append(pw[k1].median)
            p2.append(pw[k2].median)
        per_case.append([
            c["id"], c["label"], c["difficulty"],
            _fmt(pw[k1], 2), _fmt(pw[k2], 2),
            f"{pw[k2].median - pw[k1].median:+.2f}" if pw[k1] and pw[k2] else "n/a",
            states[c["id"]],
            _fmt(mg[k1], 2), _fmt(mg[k2], 2),
            compare(mg[k1], mg[k2], higher_is_better=True),
        ])

    # O9: grouped by difficulty, primary score only
    order = (V2_BETTER, V2_WORSE, WITHIN_NOISE, UNDETERMINED)
    grouped = []
    field, groups = case_groups(d.cases)
    for group in groups + [None]:
        ids = [c["id"] for c in d.cases if group is None or c[field] == group]
        meds = {v: [pw[(v, i)].median for i in ids if pw[(v, i)]] for v in d.versions}
        grouped.append([group or "**all**", len(ids)]
                       + [f"{median(meds[v]):.2f}" if meds[v] else "n/a" for v in d.versions]
                       + [sum(states[i] == s for i in ids) for s in order])
    pmean, se = paired_difference(p1, p2) if p1 else (None, None)

    return "\n".join([
        "### O7. Logprob check and overview",
        "",
        "> 中文：每一筆先檢查 logprobs 是不是描述實際輸出的那段文字；缺漏（missing）或"
        "對不上（mismatch）的不計分。P(wrong) = log10「第一個 token 不是正確標籤」的機率，"
        "越低越好，-6 大約是百萬分之一。spread 是同一個 prompt 5 次之間的差距，"
        "因為第一個 token 的分布跟抽樣無關，這個差距只會來自伺服器端。",
        "",
        table(["version", "calls", "logprobs ok", "missing", "mismatch",
               "median case P(wrong), log10", "worst case P(wrong), log10",
               "largest same-case spread", "bounded values",
               "cases with identical top-20 in every call"], overview),
        "",
        "P(wrong) is the chance of a wrong first token under the model's raw "
        "distribution, i.e. at temperature 1; at 0.7 it is smaller. It is not an "
        "error rate that was observed. Logprobs arrive in steps of about 1.2e-7, "
        "so values near -6.9 are coarse, and a gold logprob of exactly 0 can only "
        "be recorded as a bound (at most about -7.2).",
        "",
        "### O8. Per case",
        "",
        "> 中文：主分數 P(wrong) 和第二個數字 margin，每個都附 5 次之間的波動。"
        "差距要大於兩邊波動中較大的那個才算；有任何一邊是上下限（bounded）就標成 undetermined。",
        "",
        table(["case", "gold", "difficulty",
               f"{v1} P(wrong) median (spread)", f"{v2} P(wrong) median (spread)",
               f"{v2} - {v1}", "P(wrong) state",
               f"{v1} margin median (spread)", f"{v2} margin median (spread)",
               "margin state"], per_case),
        "",
        f"### O9. P(wrong) by {field}",
        "",
        table([field, "cases", f"{v1} median", f"{v2} median"] + list(order), grouped),
        "",
        (f"Paired per-case difference of median P(wrong), log10 ({v2} - {v1}), over the "
         f"{len(p1)} cases where both sides are exact: {pmean:+.2f}"
         + ("" if se is None else f" +/- {se:.2f} (SE)") + ". Negative favours v2.")
        if p1 else "No case has exact P(wrong) on both sides, so no paired difference.",
    ])
