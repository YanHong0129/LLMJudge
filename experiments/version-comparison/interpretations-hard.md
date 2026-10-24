## Interpretations

_Draft written by Claude after reading the observations and the raw rows; to
be reviewed and rewritten by the author. Each point is an inference and may be
wrong. Numbers marked (raw rows) come from inspecting `calls.jsonl` directly._

1. **The harder cases were not harder for this model.** Both versions answered
   all 300 calls correctly, every one of the five case types scored 100% (O5),
   and no case was unstable (O3). By the logprob measure the hard set is also
   no harder than the original: the median case P(wrong) under v1 is -7.22 in
   both sets, under v2 -6.58 here against -6.71 there (O7, and the same table
   in `RESULTS-logprobs.md`).

2. **A likely reason: the cases had to be unambiguous, and that made them
   easy.** To keep a single defensible answer, most hard cases spell out the
   real request - "the main reason I'm writing", "I'm not asking for a refund",
   "none of that is the problem". Those signposts are what a careful human
   needs, and they also point the model straight at the answer. Difficulty that
   comes from genuine ambiguity is exactly what a gold-label test has to leave
   out. This explanation was not tested; a set without signposts would test it,
   but its gold labels would be harder to defend.

3. **The one difference between v1 and v2 that has now appeared twice: v2
   puts a little more probability on non-label tokens.** On the primary score
   v2 is better on 0 cases and worse on 5, and over the 10 cases exact on both
   sides it is higher by +0.52 +/- 0.10 log10 (O9). The original set gave
   0 better, 4 worse and +0.40 +/- 0.11. Two separately written case sets moving
   the same way is more than either shows alone. As before, most of the
   non-label probability is "other" in other languages (`和其他`, `与其他`,
   ` अन्य`) and a markdown `#`, and the `#` share rises from 12% under v1 to 27%
   under v2 (raw rows). In absolute terms this is roughly 6e-8 against 3e-7:
   it changed no answer in 600 calls across the two sets.

4. **The logprob failure on `technical` is reproducible.** All 70 calls
   answered `technical` failed the per-row check (40 missing, 30 mismatched),
   and all 230 others passed (raw rows) - the same split as the original set.
   Whatever causes it is tied to that label, not to particular emails.

5. **Serving variation again.** An identical top-20 list in every call for
   5 of 30 cases under v1 and 0 of 30 under v2, and P(wrong) moving by up to
   2.06 log10 units between calls with nothing changed (O7).

6. **One case read by hand, as in the logprob run.** In hr01 - a thread whose
   quoted part is about a broken charger - v1's margin over the nearest wrong
   label is exact at 16.97, while v2's lower bound is already 21.48, more than
   either side's spread apart. That is the single case here where v2 visibly
   pushes the competing label (technical) further down. The code's
   conservative rule marks it undetermined, as agreed.

## Not done / limitations

- **The hard set was written by the same person who wrote the original set**
  (with Claude), using five patterns chosen in advance; no model was used to
  find cases it gets wrong, on purpose, to avoid selection bias. The gold labels
  were checked by the experimenter only.
- **Signposts.** Most hard cases name the real request explicitly (point 2).
  A set without them was not tried.
- **No logprob data for `technical`** - 7 of 30 cases.
- **Two calls were retried after the main run.** v1 hr03 rep 1 and v2 hb03
  rep 2 timed out and were answered when the run was resumed, 87 and 52
  minutes after their failed attempts; the failed attempts stay in
  `calls.jsonl` as `api_error` rows.
- **Long run window:** about 95 minutes, slower than the earlier runs because
  of repeated rate limits and slow responses; provider state over that time was
  not controlled.
- Same model, provider, temperature and prompts as the logprob run, and the
  same limits on P(wrong) resolution, top-20 bounds and the conservative
  comparison rule.
