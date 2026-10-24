# Summary: is the new prompt better, or is it noise?

Material for a field note, not the field note itself. Every statement below is
tagged with where it stands:

- **[built]** the code exists and its offline tests pass
- **[measured]** it came out of real API calls, with the raw data linked
- **[inferred]** a reading of the measurements that could be wrong
- **[not done]** planned or obvious, but not carried out

Details and the reasoning behind each choice are in [`NOTES.md`](NOTES.md) (中文).

---

## The question

When a prompt changes and the score moves, is the new version actually better,
or did the score just move the way it moves anyway?

## The setup [built]

- **Task.** Classify a customer-support email as `refund`, `technical`,
  `billing` or `other`. 30 synthetic emails ([`cases.jsonl`](cases.jsonl)), each
  with one gold label and a written reason; 14 are built around a misleading
  keyword ("careful"), 16 are plain ("clear").
- **Versions.** [`v1`](prompts/v1.txt) names the four labels.
  [`v2`](prompts/v2.txt) is v1 plus a decision rule, a definition per label and
  four examples. Everything else - the opening line, the email block, the
  output instruction - is identical, so the only difference is what v2 adds.
- **Model.** `google/gemma-4-31b-it` through OpenRouter, pinned to one provider
  (Novita, bf16, no fallbacks), temperature 0.7, no seed.
- **Design.** Every version x case is called 5 times. Within each repeat the 60
  calls are shuffled with a fixed seed, so v1 and v2 are interleaved in time.
- **Recording.** One JSON line per call: raw output, strict and lenient parsed
  label, requested and served model and provider, every parameter, timing,
  retries, tokens and cost. Failed calls are recorded, not dropped. A results
  folder cannot be resumed with different settings.
- **Analysis.** Per-round accuracy and its spread across repeats; every
  pairing of a v1 round with a v2 round; per-case paired difference with a
  standard error; negative and positive flips against a same-version baseline;
  a three-state per-case verdict where 3/5 -> 2/5 is "unstable", not a flip.
- **Tests.** 71 offline unit tests; the first report regenerates byte-for-byte
  after later code changes.

## Run 1: accuracy [measured]

[`RESULTS.md`](RESULTS.md) - 300 calls, 2026-10-22, $0.0103.

| | v1 | v2 |
|---|---|---|
| correct, all 5 rounds | 150/150 | 150/150 |
| same-version spread | 0 pp | 0 pp |
| cases answered identically 5/5 | 30/30 | 30/30 |
| negative / positive flips | 0 / 0 | |

Every call was served by the pinned provider, ended with `stop`, and parsed.

## Run 2: first-token logprobs [measured]

[`RESULTS-logprobs.md`](RESULTS-logprobs.md) - 300 calls, 2026-10-23, $0.0103.
Same model, prompts, cases and seed, with the top-20 first-token logprobs
recorded. Every label is a single token for this model, so the first token's
distribution is the distribution over answers.

- **Accuracy:** 150/150 for both versions again.
- **Temperature check** ([table](results/logprobs/temperature-check.md)): the
  same calls at T=0.7 and T=1.0 give margin ratios of 0.97-1.00, not 0.70. The
  provider reports the raw distribution; the scores do not depend on temperature.
- **Per-row check:** 220/220 calls for refund, billing and other had logprobs
  that matched the answer. **80/80 calls answered `technical` failed** - 46
  with no logprobs, 34 with logprobs for the end-of-turn token `<turn|>`.
- **Serving variation:** the same prompt on the same case returned an identical
  top-20 list in every call for 2/30 cases (v1) and 0/30 (v2). The primary score
  moved by up to 1.6 log10 units between calls with nothing changed.
- **Primary score, P(wrong)** = log10 P(first token is not the gold label), lower
  is better: v2 better 0, worse 4, within noise 7, undetermined 19 (a bound on
  either side, or no logprobs). Over the 11 cases exact on both sides, v2 is
  higher by +0.40 +/- 0.11.
- **Secondary score, margin** against the strongest wrong label: undetermined
  for every case under the report's rule, because wrong labels rarely reach
  the top 20 and the margin is then only a bound.

## Run 3: a harder case set [measured]

[`RESULTS-hard.md`](RESULTS-hard.md) - 300 calls, 2026-10-23, $0.0109.
30 new emails ([`cases-hard.jsonl`](cases-hard.jsonl)) in five patterns -
quoted threads, several requests with one marked as main, other-category
vocabulary, the request buried at the end, no category keyword - written
without screening them on any model. Everything else as in run 2.

- **Accuracy:** 150/150 for both versions; every pattern 100%; no case unstable.
- **Logprobs:** no harder than the original set (median case P(wrong) under v1:
  -7.22 in both).
- **v2 vs v1 on P(wrong):** better 0, worse 5, within noise 5, undetermined 20;
  +0.52 +/- 0.10 over the 10 exact cases - the same direction as run 2.
- **Per-row check:** 70/70 `technical` calls failed again; 230/230 others passed.
- Two calls timed out and were filled in by resuming the run; the failed
  attempts remain in the data.

## Stage 2: replies scored by an LLM judge [pilot and judge check measured; full run not done]

Same 30 emails; [`reply-v1`](prompts/reply-v1.txt) vs [`reply-v2`](prompts/reply-v2.txt)
(v2 adds five reply guidelines that line up with the judge's scale), written by
the same Gemma model; judged by `openai/gpt-4.1-mini` at temperature 0 with
[`judge.txt`](prompts/judge.txt), each reply three times.

- **Judge check** (`results/stage2/judge-check/`, 39 calls): 13 replies of known
  quality - good, off-target, over-promising, rude. 13/13 landed in their
  expected range by median. The same reply still got 4, 3, 3 in one case at
  temperature 0, and a subtler problem (a password sent by email) went
  unmentioned.
- **Pilot** (`results/stage2/pilot/`, 6 replies x 3 judgments): all 18 scores
  were 5. v2's replies averaged 80 words against v1's 117.
- **Stronger judges on the same checks** ([`judge-comparison.md`](results/stage2/judge-comparison.md)):
  plausible promises caught on the 1-5 scale by `gpt-4.1-mini` 2/6, `gpt-4.1` 4/6;
  pairwise 4/6 and 6/6. `claude-sonnet-5.5` was truncated in 19 of 87 calls
  (it reasons first and hit `max_tokens` 200), so its 1-5 numbers are incomplete.
- **Full run with `gpt-4.1`** ([`RESULTS-stage2.md`](RESULTS-stage2.md), 300 replies,
  900 scores, 300 pairs, $1.66): **v1 ahead.** 1-5 mean 4.96 vs 4.63 (paired
  -0.33 +/- 0.10); pairwise v1 110, v2 10, ties 30. Most of v1's wins come with
  reasons about specific, actionable help where v2 only passed the request on;
  wins tied to v1 claiming work is already done are a minority (18 of 110 by a
  word-list tag). v2 cut such claims from 35 replies to 7. Judge noise at T=0 is
  small (identical triple scores for 293 of 300 replies); the longer reply won
  97 of 120 decisive pairs, and length is confounded with version.

## Pilots and probes [measured]

| what | calls | cost | where |
|---|---|---|---|
| run 1 pilot | 6 | $0.0002 | `results/pilot/` |
| logprob probe | 2 | ~$0.00004 | not saved (inline check) |
| logprob pilot, first version | 12 | $0.0004 | `results/logprobs/superseded-2026-10-23/` |
| logprob pilot, after the fixes | 12 | $0.0004 | `results/logprobs/pilot*/` |

Total spend across everything: about **$0.022** of a $5 balance.

## What it seems to mean [inferred]

Full drafts: [`interpretations.md`](interpretations.md),
[`interpretations-logprobs.md`](interpretations-logprobs.md). In short:

1. **This test set cannot rank the two prompts.** Both are always right, and
   their logprob differences are about as large as the serving noise.
   "Cannot tell" is the result, not "equally good".
2. **The difficulty labels were a guess.** The 14 "careful" cases were as easy
   for the model as the clear ones.
3. **"Nothing changed" still has noise.** The logprobs are independent of
   sampling, yet they differ from call to call.
4. **The instrument can fail selectively.** Logprobs were missing or misaligned
   for exactly one label, so a logprob-based average would silently exclude a
   category.
5. **Two reasonable scores pointed opposite ways.** P(wrong) rose slightly under
   v2, mostly from look-alike tokens (`#`, "other" in other languages); by
   hand, v2's margin over the nearest wrong label rose on four careful cases
   (r05, r07, o05, o07). The code's conservative rule does not call those four.

6. **Making cases unambiguous made them easy.** The hard set needed explicit
   signposts ("the main reason I'm writing") to keep one defensible answer,
   and those signposts point the model at it (run 3).
7. **One small difference replicated:** v2 puts slightly more probability on
   non-label tokens, in two separately written case sets (runs 2 and 3). It
   changed no answer.
8. **The judge is part of the measurement.** A judge that passes obvious
   known-bad replies can still reward plausible over-promising; a stronger
   model and pairwise judging both reduced that, neither removed it (stage 2).
9. **A prompt change can fix the targeted problem and cause another.** v2's
   "don't promise, pass it on" cut over-promising, and made replies less
   helpful; on an overall rubric v2 lost (stage 2).

## Not done [not done]

- Comparison B (same prompt, different models).
- A weaker writer model for the classification task, which might separate v1 and v2 there.
- A rubric that states how to weigh helpfulness against avoiding promises.
- Rerunning Sonnet as a judge with a larger `max_tokens`.
- Explaining the `technical` logprob failure or the serving variation.
- A second annotator for the gold labels.
- Runs on other days, other providers, other temperatures.

## Reproduce

```bash
export OPENROUTER_API_KEY=...
python3 run.py full && python3 analyze.py
python3 run.py full --config config-logprobs.json && python3 analyze.py logprobs/full
```
