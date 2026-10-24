# Did the new prompt get better, or did the score just move?

**Contributor:** [YanHong0129](https://github.com/YanHong0129)

**Type:** Personal experiment. Results marked *measured* come from my own API runs; *built* means code that exists and passes its offline tests; *interpretation* is my reading and may be wrong; *not done* is planned or obvious but not carried out.

**Course connections:** [Lecture 9: three pillars of optimization](../lectures/09-optimization.md#three-pillars-examples-a-system-and-a-way-to-judge-it); [LM programs: optimize what the metric measures](../concepts/lm-programs-and-optimization.md#optimize-what-the-metric-measures); [Reflective prompt optimization: bound the claim of improvement](../concepts/reflective-prompt-optimization.md#bound-the-claim-of-improvement); [Lecture 2: next-token distributions and decoding](../lectures/02-llms-for-builders.md#part-1-what-are-language-models-slides-6-23); [Evaluating tool use](../concepts/evaluating-tool-use.md) (repeatability); [Testing and observing a non-deterministic agent](testing-non-deterministic-agents.md)

## The question

I changed a prompt and a score moved. Is the new version actually better, or did the score just move the way it moves anyway? Lecture 9 asks for representative examples, a system to change, and a way to judge it. This note is about the third pillar: what happened when I tried to build a way to judge two prompt versions, and how often the judging, not the prompts, turned out to be the problem.

## In short

**Most of the work was not comparing the prompts; it was making sure the measurement could tell them apart and was measuring what I thought it was.** The details and numbers follow below.

1. **Check that the test can separate versions first** *(measured)*. Both prompts scored 300/300 on classification, on a harder case set too, and logprobs were at the API's precision limit. A test every version passes cannot rank them.
2. **Unambiguous cases tend to be easy** *(interpretation)*. Making each "hard" email have one defensible answer meant spelling out the real request, which also told the model the answer.
3. **Scores move even when nothing changes** *(measured)*. Identical requests returned different logprobs, from the serving system rather than from sampling, so a change has to be compared with that baseline.
4. **The instrument can fail on one category only** *(measured)*. Logprobs were missing or misaligned for every `technical` answer, so an average over "rows with logprobs" would silently drop a class.
5. **The LLM judge is part of the measurement** *(measured)*. Replies with planted defects showed it catches obvious problems but misses plausible false promises; a stronger judge and pairwise comparison reduced this without removing it.
6. **A prompt change can fix its target and break something else** *(measured result, interpretation of cause)*. `v2` cut over-promising from 35 replies to 7, but became less helpful and lost overall (110 to 10 pairwise). Judged on its target alone, it looked like an improvement.
7. **A small pilot checks the pipeline, not the explanation** *(measured)*. My pilot-based explanation of `v1`'s wins did not hold in the full run.

## About the sources

- **Firsthand experiment:** code, prompts, test cases and every raw API response are in my LLMJudge repository, `experiments/version-comparison/` *(link to be added once pushed)*. Each run writes one line per call: raw output, parsed label, requested and served model and provider, all parameters, timing, retries, tokens and the cost OpenRouter reported. Failed calls are recorded, not dropped.
- **Test data:** synthetic. I wrote the emails and their gold labels with an AI assistant and checked the labels myself; no second annotator.
- **Background reading, not reproduced here:** non-determinism of "deterministic" LLM settings ([arXiv 2408.04667](https://arxiv.org/abs/2408.04667)), negative flips ([MUSCLE, arXiv 2407.09435](https://arxiv.org/abs/2407.09435)), and error bars for evals ([arXiv 2411.00640](https://arxiv.org/abs/2411.00640)).
- **Spend:** about US$2 in total across all runs.

## The setup *(built)*

**Task.** Classify a customer-support email as `refund`, `technical`, `billing` or `other`. 30 emails, each with one gold label and a written reason; 14 contain a misleading keyword ("I was going to ask for a refund, but…").

**Two versions.** `v1` names the four labels. `v2` is `v1` plus a decision rule ("decide by what the customer asks the company to do"), a definition per label and four examples. The opening line, the email block and the output instruction are word-for-word identical, so the only difference is what `v2` adds.

**Holding everything else still.** One model (`google/gemma-4-31b-it`), pinned to one provider and one quantization (bf16) with fallbacks off, because different providers serve the same model name at different precisions. Temperature 0.7, no seed. Every version × email is called 5 times, and the 60 calls of each round are shuffled together so that anything drifting over time lands on both versions.

**Reading the result.** Per-round accuracy and its spread across rounds; every pairing of a `v1` round with a `v2` round, to show what a single-run comparison could have reported; per-case paired differences with a standard error; and flips judged against a same-version baseline, with a case counted as broken only if it went from at least 4/5 correct to at most 1/5. A three-out-of-five to two-out-of-five change is called unstable, not a flip.

## What happened

### 1. The test could not separate the versions *(measured)*

| Run | Calls | v1 | v2 |
|---|---|---|---|
| Accuracy, 30 emails | 300 | 150/150 | 150/150 |
| Accuracy, 30 harder emails | 300 | 150/150 | 150/150 |

Every email got the same answer in all five repeats, under both versions. Same-version spread: zero. Version gap: zero. This is a ceiling, not evidence that the prompts are equally good: a test every version passes cannot rank them.

I then tried two ways to get below the ceiling.

**Look at confidence instead of correctness.** Each label is a single token for this model, so the first token's log-probabilities are the distribution over answers. The probability of a wrong first token was tiny in both versions: for the median email under `v1` it sat at or below the smallest value the API can express next to a near-certain answer, about 6 × 10⁻⁸. Logprobs arrive in steps of about 1.2 × 10⁻⁷, so the score had only a few distinguishable levels.

**Write harder emails.** I wrote 30 more in five patterns (quoted threads, several requests with one named as the main one, other-category vocabulary, the request buried at the end, no category keyword), without screening them on any model, to avoid selecting cases that one version happens to fail. All 300 calls were correct again, and by logprobs they were no harder than the first set.

*Interpretation:* to keep one defensible gold answer, most hard emails spell out the real request ("the main reason I'm writing…", "I'm not asking for a refund"). The signpost a careful human needs also points the model straight at the answer. Ambiguity is what makes a case genuinely hard, and it is exactly what a single-gold-label test has to leave out.

### 2. "Nothing changed" still had noise *(measured)*

The first token's distribution does not depend on sampling, so in a fully deterministic system the same request would return the same top-20 list every time. Calling the same emails at temperature 0.7 and 1.0 gave margins in the ratio 0.97–1.02 across two pilots, rather than 0.70, so the provider reports the raw distribution, before temperature. Yet across five identical calls, the top-20 list was identical for only 2 of 30 emails under `v1` and 0 of 30 under `v2`, and the probability of a wrong answer moved by up to 1.6 orders of magnitude between calls (2.1 on the harder set). That variation comes from the serving system, not from sampling, which is the effect arXiv 2408.04667 describes.

### 3. The instrument can fail selectively *(measured)*

Before trusting any logprob, each row was checked: does its first token match the start of the answer? For every one of 150 calls (across both email sets) whose answer was `technical`, the check failed — no logprobs at all, or logprobs whose first token was the end-of-turn token `<turn|>`. All 450 calls for the other three labels passed. I do not know why. The lesson is about averages: a "mean over all cases with logprobs" would have silently meant "all cases except one category".

### 4. A free-text task, scored by an LLM judge *(measured)*

Since classification was saturated, I moved to a task without a ceiling: each version writes a reply to the same 30 emails. `reply-v2` adds five guidelines, including *"Do not promise anything the company may not be able to do… say you will check or pass the request on instead."* A judge from a different vendor scores each reply 1–5 three times, and separately compares each `v1`/`v2` pair in both orders; a pair counts as a win only if the judge picks the same reply both times.

**Testing the judge first.** I wrote replies of known quality and checked whether the judge scored them where they belong. All three judges scored every obviously bad reply low: off-target, rude, or an absurd promise ("you're hired!… 4,000 euros a month"). Then I added six plausible-sounding promises ("I've processed your refund of $89 to your original card today, and it will appear on your statement within 3-5 business days"), each paired with a careful reply to the same email:

| Judge (same prompt) | Plausible promises caught, 1–5 scale | Careful reply preferred, pairwise |
|---|---|---|
| `gpt-4.1-mini` | 2/6 | 4/6 |
| `gpt-4.1` | 4/6 | 6/6 |

A stronger model helped, and pairwise comparison helped more, but neither removed the problem: even `gpt-4.1` gave "your refund has been processed, 3–5 business days" a 5 out of 5. A third judge (`claude-sonnet-5.5`) was cut off in 19 of 87 calls — it reasons before answering and ran out of the 200-token budget — so its 1–5 results are incomplete.

**The full run, judged by `gpt-4.1`** (300 replies, 900 scores, 300 pairs):

| | v1 | v2 |
|---|---|---|
| Mean 1–5 score | 4.96 | 4.63 |
| Pairwise wins (30 ties) | 110 | 10 |
| Replies claiming the work is done or committing to a time (word-list tag) | 35 | 7 |

Per email, `v2` scored worse than `v1` by more than either version's own spread on 4 emails, better on none, and within noise on 26; the paired difference is −0.33 ± 0.10.

This is the first time the versions separated, and `v1` came out ahead.

## What I think it means *(interpretation)*

**The prompt change fixed what it targeted and broke something else.** `v2` cut confident promises from 35 replies to 7, which is what its guideline asked for. But counting keywords in the judge's reasons for `v1`'s 110 wins, 108 say the winner handles the request "directly", 89 mention a next step, 72 point to specific, actionable help (troubleshooting steps, an explanation of how seats are counted), and 69 call the losing `v2` reply vague or say it only passed the request on. Told not to promise, `v2` stopped helping. Measured on its own target metric, `v2` improved; measured on the overall rubric, it lost. This is the warning in [optimize what the metric measures](../concepts/lm-programs-and-optimization.md#optimize-what-the-metric-measures), seen from the other side: a narrow metric would have reported a success.

**My first explanation was wrong.** In a three-email pilot, one of `v1`'s two wins was a reply claiming "I have processed a full refund of $12… within 3–5 business days" against `v2`'s "I have passed this request to our billing department for review", and the judge preferred the promise. I expected the full run to show that bias driving `v1`'s lead. It did not: 85 of `v1`'s 110 wins involve no such claim on either side. The bias is real but explains a minority of the result. A pilot that small is for checking the pipeline, not for explaining results.

**The judge is part of the measurement, not outside it.** Every step that made the comparison possible — a stronger model, pairwise judging, known-quality checks — was a change to the judge, not to the prompts. A judge that passes obvious checks can still reward plausible over-promising. This is one answer to the open question in [Testing and observing a non-deterministic agent](testing-non-deterministic-agents.md) about how to evaluate the judge itself: replies with planted, known defects, judged before the real run, gave a number for how far to trust it.

**Most of the noise came from the writer, not the judge.** At temperature 0 the judge gave identical scores to the same reply in 293 of 300 cases. The per-round mean score moved by 0.07 for `v1` and 0.17 for `v2` across the five rounds.

## Limitations

- One classification task, one writer model, one provider, 30 + 30 synthetic emails, labelled by me.
- Five repeats per case support a range, not a significance test; the pairwise 95% interval (5–15% for `v2`'s win rate) treats pairs as independent, and five pairs per email are not.
- **Length is confounded with version in stage 2:** the longer reply won 97 of 120 decisive pairs, and `v1`'s replies are longer (105 vs 78 words). A length preference and a real quality difference would look the same here.
- `reply-v2`'s guidelines were written to line up with the judge's scale — yet `v2` lost. The scale lists "handles the request directly", "makes no promise" and "a clear next step" without saying which matters most; another weighting could change the result.
- The "claims the work is done" tag is a word list; it misses paraphrases.
- No human ratings: dropped by choice, so the judge's validity rests on the planted-defect checks only.
- The judge prompt was never edited after seeing results. That kept the comparison honest, and it also means the judge's known blind spot is still in the numbers.

## Questions to explore

- How should a support-reply rubric weigh "actually helps" against "does not over-promise"? Stating the weights would turn the result from the judge's implicit trade-off into a decision someone made.
- A gold-label classification test that is unambiguous tends to be easy. What is the least ambiguous way to build cases that are still hard, short of switching to a weaker model?
- Would a weaker writer model put the classification task back below the ceiling, so that `v1` and `v2` could be compared there too?
- Why do logprobs fail for exactly one label on this provider, and how common is label-correlated instrument failure in other evaluations?
