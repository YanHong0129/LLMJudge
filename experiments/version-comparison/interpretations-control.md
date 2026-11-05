## Interpretations

_Draft written by Claude after reading the observations and the raw rows; to
be reviewed and rewritten by the author. Each point is an inference and may be
wrong._

1. **The test set can detect at least one realistic regression.**
   `control-keyword` is v1 plus one bad rule ("pick the category whose words
   appear most"). It scored 27/30 in every round against v1's 30/30 (O1), lost
   in all 25 single-run pairings (O2), and its negative flips (10%) sit on a
   noise baseline of 0% (O3). So run 1's "v1 and v2 both 100%" is not only a
   test that cannot fail: a prompt that reads emails badly does lose points
   here. This turns lesson 1 of the conclusion from an inference into a
   measurement, for this one kind of regression.

2. **Only the careful cases carried the signal.** The 16 clear cases stayed at
   100% under both prompts; the drop is entirely in the 14 careful cases
   (100% vs 78.6%, O5). A test set made only of clear cases would have scored
   the bad prompt as equal to v1. The trap cases are what gives the set its
   power.

3. **Only 3 of the 14 traps worked, and the ones that worked are the ones where
   the misleading words outnumber the real request.** r05 is almost all crash
   detail with a refund request at the end; o05 and o07 are non-customers whose
   emails are full of billing and outage words (O3). Traps such as t06, where
   the words for the real problem are at least as many as the misleading ones,
   still came out right. The bad rule was applied consistently - each broken
   case was wrong 5/5, the same way each time (O4) - so this is a systematic
   regression, not added randomness.

4. **"Clearly not noise" and "would generalise" are two different questions.**
   Against rerun noise the gap is unambiguous: 10 pp against a spread of 0 pp.
   But the paired per-case interval, which asks whether a new set of cases
   would show a drop, is -20.9 pp to +0.9 pp and includes zero (O2), because
   the whole drop comes from 3 cases out of 30. A regression rule that only
   compares the gap with same-version noise would flag this; a rule that also
   asks for a case-level interval excluding zero would not, with 30 cases.
   Which one is right depends on whether you care about these exact cases
   (a fixed regression suite) or about the population they stand for.

## Not done / limitations

- One bad prompt, one kind of regression. Detecting it does not show the set
  would detect others, for example a prompt that breaks the output format or
  that only fails on refund cases.
- The bad rule was written knowing what the traps look like, so it is a
  friendly test of the trap cases. A regression found in the wild would not be
  designed to hit them.
- One model (`google/gemma-4-31b-it`), one provider, temperature 0.7, as in
  run 1. v1 was rerun in the same window (2026-11-05) rather than reusing its
  2026-10-22 results.
- 2 calls (v1 r04, control-keyword b07) failed with API errors on the first
  pass and were answered on a resume; the failed rows stay in `calls.jsonl`.
