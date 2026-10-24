## Interpretations

_Draft written by Claude after reading the observations and the raw rows; to
be reviewed and rewritten by the author. Each point is an inference and may be
wrong. Numbers marked (raw rows) come from inspecting `calls.jsonl` directly,
not from a table above._

1. **Accuracy is at the ceiling again, so this run was only ever about the
   logprob scores.** Both versions answered 300/300 correctly (O1), the same as
   the first run.

2. **The logprob instrument failed for one label entirely, which makes its
   coverage biased.** All 80 calls whose answer was `technical` failed the
   per-row check: 46 returned no logprobs and 34 returned logprobs whose first
   token was the end-of-turn token `<turn|>` (raw rows). All 220 calls for the
   other three labels passed. So every logprob number in O7-O9 describes
   refund, billing and other only - 22 of the 30 cases - and says nothing about
   technical. Because the failure follows the label rather than chance,
   averaging over "all cases with logprobs" would quietly mean "all cases
   except one category". Why it happens is not known; a provider-side problem
   aligning logprobs with that token is a guess, not something this run tested.

3. **Server-side variation is the most solid finding here.** The first token's
   distribution does not depend on sampling (the temperature check showed the
   reported logprobs do not change with temperature), so the same prompt on
   the same case should return the same top-20 list every time. It did in 2 of
   30 cases for v1 and 0 of 30 for v2 (O7), and P(wrong) moved by up to 1.6
   log10 units between calls with nothing changed. That is consistent with the
   serving-side nondeterminism described in arXiv 2408.04667, and it is as
   large as most of the differences between versions.

4. **On the primary score, v2 is never better and sometimes slightly worse -
   but "worse" mostly means extra probability on look-alike tokens, not on
   wrong categories.** P(wrong) states (O9): v2 better 0, worse 4, within noise
   7, undetermined 19. Over the 11 cases where both sides are exact, v2's
   P(wrong) is higher by +0.40 +/- 0.11 log10 - but those 11 are the cases that
   happened not to sit at the resolution floor, not a random sample. Looking at
   where the non-gold probability actually goes (raw rows), most of it is "other"
   written in other languages (`和其他`, `与其他`, ` अन्य`) and a markdown `#`,
   whose share rises from about 11% under v1 to 21% under v2. The strict parser
   counts those as wrong, so P(wrong) does too - but they are format and
   language slips, not a different category. In absolute terms both versions
   sit around 10^-6.7 to 10^-7.2: practically never wrong.

5. **The secondary score points the other way on the hard cases.** Against the
   nearest wrong *label*, v2's margin is only a lower bound on most cases, so
   the report marks them undetermined. But on four careful cases v1's margin is
   exact and v2's lower bound already exceeds it by more than either side's
   spread: r05 (17.40 vs at least 21.89), r07 (18.78 vs at least 22.09), o05
   (14.42 vs at least 17.80), o07 (16.45 vs at least 17.77). Read by hand, that
   suggests the definitions and examples in v2 push competing categories further
   down on exactly the cases built around misleading keywords, while slightly
   raising the share of format tokens. The report's comparison rule treats any
   bound as undetermined, which is safe but throws these four away.

6. **Overall: on this test set, v2's changes live in the far tail and are about
   the size of the serving noise.** Neither score shows a difference that would
   change an answer. The experiment's useful output is not "v2 is better" or
   "v2 is worse" but how a version comparison can look different depending on
   which score is used, and how much of the signal the measuring instrument
   itself can add or remove.

## Not done / limitations

- **No logprob data for `technical`.** All 80 technical calls failed the
  per-row check; logprob results cover 22 of 30 cases and 3 of 4 labels.
- **Resolution floor.** Logprobs arrive in steps of about 1.2e-7. Many values
  sit at or near that floor (bounded values in O7), so P(wrong) has only a few
  distinguishable levels for the most confident cases.
- **Top-20 only.** Wrong labels usually fall outside the top 20, so the margin
  is mostly a lower bound.
- **Conservative comparison rule.** Any bound makes a case undetermined, even
  when a one-sided bound is already decisive (point 5 reads four such cases by
  hand; the code does not).
- **P(wrong) follows the strict parser.** "other" in another language counts
  as wrong. A score that grouped translations with their label would read
  differently for the "other" cases.
- **Raw distribution, not the sampling one.** P(wrong) is the chance of a wrong
  first token at temperature 1; the run sampled at 0.7. It is a model property,
  not an observed error rate.
- **One task, one model, one provider (Novita, bf16), 30 synthetic cases, 5
  repeats, one 21-minute window** (2026-10-23). Same limits as the first run.
- **Cause of the technical failure and of the serving variation not
  investigated.** Both are observed, neither is explained.
