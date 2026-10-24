## Interpretations

_Draft written by Claude after reading the observations; to be reviewed and
rewritten by the author. Each point is an inference and may be wrong._

1. **This run cannot say whether v2 is better than v1.** Both versions answered
   all 300 calls correctly (O1), so there is no gap to measure and no flip to
   count (O2, O3). That is a ceiling effect, not evidence that the two prompts
   are equally good: a test set that every version passes cannot rank them.
   An equally valid reading is that the extra definitions and examples in v2
   bought nothing *on this test set* - but "on this test set" is doing all the
   work in that sentence.

2. **The cases I labelled "careful" were not hard for this model.** The 14
   cases built around misleading keywords (O5) were answered as reliably as the
   16 clear ones. Whatever makes a case hard for a human skimming an email is
   apparently not what makes it hard for gemma-4-31b. Difficulty labels written
   by the test author are a guess until a model actually gets something wrong.

3. **Zero same-version noise here does not mean the model is deterministic in
   general.** Every case gave the same answer 5 times out of 5 at temperature
   0.7 (O4). The likeliest explanation is that a one-word answer from a
   confident model leaves almost no room for sampling to change anything: if
   the model puts, say, 99% of its probability on one label, temperature 0.7
   barely moves that. This run did not record token probabilities, so that
   explanation is untested. The noise measured in the main LLMJudge project
   (free-text summaries scored by a judge and by embeddings) was not zero, and
   this result should not be read as contradicting it - a different task with a
   different output length.

4. **The run itself was clean enough that the null result is not an artefact.**
   All 300 calls were served by the pinned provider, the same model id, and
   ended with `finish_reason=stop`; there were no parse failures and no API
   errors (O6). The 7 retries were rate limits (HTTP 429) that succeeded on
   retry and do not change any answer.

## Not done / limitations

- **One task, one model, one provider, one temperature.** Nothing here
  generalises beyond 4-way email classification with `google/gemma-4-31b-it`
  served by Novita in bf16 at temperature 0.7.
- **30 synthetic cases, written by one person** (the experimenter, with Claude),
  and the gold labels were checked by the same person. No real customer email,
  no second annotator, no inter-annotator agreement.
- **5 repeats per case.** Enough to see a spread, not to estimate a tail. With
  zero spread observed, the honest statement is "no variation in 5 samples",
  not "no variation".
- **The test set saturated.** Both versions scored 100%, so this run has no
  power to detect a difference in either direction.
- **Accuracy only.** Token probabilities were not requested, so there is no
  measure of how confident each answer was - which is the measure that could
  still separate two versions that are both always right.
- **Comparison B (switching models) and the LLM-judge stage were not run.**
- **Single run window** (about 27 minutes on 2026-10-22). Provider behaviour on
  other days was not sampled.
