I ran a small experiment on comparing two prompt versions and would like to contribute it as a field note. Before opening a PR, I'd like your view on whether it fits and how to scope it.

**The question:** when a prompt change moves a score, how do you tell a real improvement from noise? (Connects to Lecture 9's "a way to judge it" pillar and the concept note on optimizing what the metric measures.)

**What I found:**

Most of the work was not comparing the prompts; it was making sure the measurement could tell them apart and was measuring what I thought it was.

1. **Check that the test can separate versions first** (measured). Both prompts scored 300/300 on a 4-way email classification task, on a harder case set too, and logprobs were at the API's precision limit. A test every version passes cannot rank them.
2. **Unambiguous cases tend to be easy** (interpretation). Making each "hard" email have one defensible answer meant spelling out the real request, which also told the model the answer.
3. **Scores move even when nothing changes** (measured). Identical requests returned different logprobs, from the serving system rather than from sampling, so a change has to be compared with that baseline.
4. **The instrument can fail on one category only** (measured). Logprobs were missing or misaligned for every `technical` answer, so an average over "rows with logprobs" would silently drop a class.
5. **The LLM judge is part of the measurement** (measured). Replies with planted defects showed it catches obvious problems but misses plausible false promises; a stronger judge and pairwise comparison reduced this without removing it.
6. **A prompt change can fix its target and break something else** (measured result, interpretation of cause). On a reply-writing task, v2 cut over-promising from 35 replies to 7, but became less helpful and lost overall (110 to 10 pairwise). Judged on its target alone, it looked like an improvement.
7. **A small pilot checks the pipeline, not the explanation** (measured). My pilot-based explanation of v1's wins did not hold in the full run.

**Draft outline:** question → in short (the seven points above) → sources → setup → what I observed (measured) → interpretation → limitations → questions to explore. About 2,300 words.

**Some Questions:**
1. Is this in scope for field-notes, given it is an evaluation experiment rather than an agent system?
2. One note, or split into two?
   - **Classification ceiling** (points 1–4): v1 and v2 could not be told apart on email classification, plus the noise and logprob issues found along the way.
   - **Validating an LLM judge** (points 5–7): testing the judge with planted defects, then the reply-writing run where v2 fixed over-promising but lost overall.
3. I drafted it with an AI assistant and checked the numbers myself. Should that be stated in the note? 