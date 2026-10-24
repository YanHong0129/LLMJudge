## Interpretations

_Draft written by Claude after reading the observations and a sample of the
judge's reasons; to be reviewed and rewritten by the author. Each point is an
inference and may be wrong. Numbers marked (raw rows) come from inspecting
`pairs.jsonl` directly, not from a table above._

1. **For the first time in this experiment, the two versions separate - and
   v1 comes out ahead.** On the 1-5 scale v1 averages 4.96 and v2 4.63; v2 is
   worse on 4 emails beyond noise, never better, and the paired difference is
   -0.33 +/- 0.10 (S4, S5). Pairwise, v1 wins 110 pairs, v2 wins 10, and 30
   are ties; v2 wins 8% of decisive pairs, 5-15% by a rough interval (S7). The
   two ways of judging agree in direction, and pairwise is far more decisive.

2. **The pilot's explanation - "the judge rewards v1's claims that the work is
   already done" - accounts for only a small part of it.** The word-list tag
   finds such a claim in 35 of v1's replies and 7 of v2's (S8). But of v1's 110
   pairwise wins, 85 involve no such claim on either side; only 18 are wins
   where the winner commits and the loser does not. The measured judge bias is
   real (judge checks, and r06 in the raw rows), but it is not what drives most
   of the result.

3. **What the judge mostly rewards is v1 doing something, where v2 hands the
   problem on.** In the judge's reasons for v1's 110 wins (raw rows), "directly"
   appears in 108, a next step in 89, and specific or actionable help -
   troubleshooting steps, an explanation of how seats are counted - in 72; 69
   describe the losing reply as vague or as only saying the request was passed
   on. v2's guideline "do not promise anything... say you will check or pass
   the request on" seems to have pushed it towards escalating instead of
   helping, and the judge counts that against it. Read this way, part of v1's
   lead is a real quality difference that the v2 guidelines caused, not only a
   judge artefact.

4. **Where v2 wins, it wins for the reason it was designed for.** Its 10 wins
   come from two emails, r08 (5) and o07 (4) plus one in r04; in the sampled
   reasons the judge prefers v2 because v1 promised an outcome or a timing the
   agent cannot guarantee (raw rows). The guideline does what it says; it just
   costs more helpfulness than it buys under this rubric.

5. **v2 traded one criterion for another.** Commitments dropped from 35 to 7
   replies, which is what the guideline asked for. Helpfulness dropped with
   them. Whether that trade is "better" depends on what the business wants
   from support replies - a question the rubric answers implicitly by weighing
   "handles the request directly" above "makes no promise".

6. **Length cannot be separated from version here.** The longer reply won 97
   of 120 decisive pairs (S7), and v1's replies are longer (105 vs 78 words).
   Within each version, length barely relates to the 1-5 score (r = -0.03 for
   v1, -0.15 for v2; S6), which argues against a simple "longer scores higher"
   bias on the 1-5 scale; but pairwise, length and version move together, so a
   length preference and a real quality difference would look the same.

7. **Judge noise is small at temperature 0; writer noise is larger.** The same
   reply got three identical scores in 149 of 150 cases for v1 and 144 of 150
   for v2 (S3), while the per-round mean moved by 0.07 (v1) and 0.17 (v2) across
   the five rounds (S4). Most of the variation comes from what the writer
   produces, not from the judge re-reading it. 30 of 150 pairs flipped with the
   order of presentation, and the judge picked the first reply 42% of the time:
   a mild preference for the second position.

## Not done / limitations

- **One judge.** `gpt-4.1` was chosen because it passed the known-quality
  checks better than `gpt-4.1-mini`, but on the 1-5 scale it still scored two
  plausible over-promising replies 5 (`results/stage2/judge-comparison.md`).
- **The rubric decides the trade-off.** The judge prompt weighs handling the
  request, avoiding promises and a clear next step without saying which matters
  most; another weighting could reverse the result.
- **v2's guidelines line up with the rubric** (stated before the run), yet v2
  lost - so the alignment did not simply hand v2 the win, but it is still part
  of how the result should be read.
- **Length and version are confounded** in the pairwise comparison (point 6).
- **The commitment tag is a word list** and can miss or misflag phrasing.
- **No human ratings.** Dropped by decision; judge validity rests on the
  known-quality checks only.
- **Five pairs per email are not independent**, so the 5-15% interval is a rough
  guide.
- **Two replies timed out** during generation and were regenerated when the run
  was resumed; their 1-5 judgments were made afterwards. The failed attempts
  stay in `replies.jsonl`.
- One writer model, one provider, 30 synthetic emails, one run window
  (2026-10-24).
