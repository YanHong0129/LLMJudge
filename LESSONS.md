# Lessons — LLMJudge

Lessons from building this project: what went wrong, why, and what changed
because of it. Every number here was measured in this project unless marked
otherwise (as of 2026-09-19).

---

## Lesson 1 — On a free tier, choosing a model is an availability decision, not only a quality decision

**One line:** the best model you can't reliably call is worse than a slightly
weaker one you can.

中文：叫不動的最好模型，比不上一個稍弱但穩定叫得到的模型。

### What happened

I needed a generator model for Chinese financial-news summaries, using
OpenRouter's free tier. I picked it by testing candidates, not by reading
model cards:

- **`z-ai/glm-5.2:free`: rejected.** It is a reasoning model. With
  `max_tokens=300` it spent 325 tokens reasoning and returned
  `content: None`, `finish_reason: "length"`, so there was no answer at all.
- **`google/gemma-4-31b-it:free`: chosen.** It isn't reasoning-first, and it
  produced clean Chinese on the first call.

On quality, Gemma was the right pick. In practice it kept failing:

- Its free endpoint sits behind **Google AI Studio's shared pool**. The 429
  error said so directly: `limit_source: upstream_provider_shared_pool`.
- **3 runs failed on rate limits, on two separate days** (runs 622, 624, 625).
  One earlier smoke test needed four 45-second waits to get a single case
  through.
- When I probed both models at the same moment, **Gemma returned 429 and the
  judge (Nex AGI, a different provider) answered normally.** The bottleneck
  was that one pool, not free models in general.

### Why retrying could not fix it

Retry with backoff is for **temporary** failures: a brief spike, or your own
per-key limit. A shared pool is a **structural** shortage. Its capacity is used
up by every free user, and waiting longer doesn't create more of it. It only
means you give up later.

I built capped exponential backoff with jitter and a 5-minute deadline per
call. It behaved exactly as designed and still couldn't get two cases through.

中文：重試是處理「暫時性」失敗的。共用池是「結構性」容量不足，等再久也變不出容量，
只是晚一點失敗而已。

### Every obvious fix had a cost

| Fix | Why it wasn't free |
|---|---|
| More retries | Moves the failure later. The run's wall-clock time grows; its success rate doesn't. |
| Fall back to another model on 429 | The model is a **confounder** (another variable that changed besides the prompt). The regression logic refuses to compare runs whose `gen_model` differs, so this gives fast results the tool itself won't judge. |
| BYOK: my own Google key through OpenRouter | Doesn't apply to `:free` model names (my key's `byok_usage` stayed at 0). It needs the paid name, which means money (list price $0.09 / $0.34 per million input/output tokens, plus a 5% OpenRouter fee) and possibly buying credits. The name change is also a model change, so it's a confounder too. |
| Switch to a less-busy free model | Cheapest, but it invalidates the existing baseline runs, so everything has to be re-run. |

### The deeper point: switching models is expensive in an evaluation system

In an ordinary app, swapping models is a config change. **In a regression
testing tool, the model is part of the measurement.** Change it, and every
stored baseline becomes incomparable.

So availability has to be settled **before** you start collecting baselines.
If you find out late, the cost is re-measuring every baseline you have. Here
it was caught while only one baseline run existed, so the damage is small.

中文：在評測系統裡，模型是量測條件的一部分。換模型 = 所有 baseline 作廢。
所以「叫不叫得到」要在累積 baseline 之前就確認，越晚發現，要重跑的越多。

### What I'd do differently

1. **Probe availability before choosing, over hours or days.** Not a burst:
   a 45-second sample told me every candidate was healthy, including one that
   had failed three runs on other days. Record a success rate per model per
   time window, and treat it as a selection criterion alongside quality and cost.
2. **Distinguish "unavailable now" from "unreliable".** A shared pool that is
   busy at 9pm and free at 11pm needs scheduling, not a different model.
   Switching models costs you every baseline; waiting costs you nothing.
3. **Record the provider for every result.** Each response says which provider
   served it, and the same model name can be served by different backends.
   *(Not done yet in this project.)*
4. **In production, pay.** Here it would cost fractions of a cent per run. The
   free tier's real price is reliability, and a regression tool that can't
   finish a run can't catch regressions.

### How it actually resolved (and the twist)

I did **not** switch models in the end. Probing four free models in interleaved
rounds a day later, the incumbent Gemma answered **4 out of 4** while
`z-ai/glm-5.2:free` was the one getting rate-limited. The run that had failed
three times went through immediately.

So the honest conclusion is narrower than "that model is unreliable":
**availability varies by time of day and is a property of the provider's pool,
not of the model.** My own 45-second probe would have told me everything was
fine, on a model that had failed three runs on other days. A burst of probes is
not an availability measurement.

中文：可用性會隨時間變動，而且是 provider 那個池子的性質，不是模型本身的性質。
短時間連續打幾次根本量不出來。

That also means the cheapest fix was the one I nearly skipped: **retry later**,
rather than switch models and invalidate the baseline.

---

## Lesson 2 — A threshold finer than your measurement error is just a random number generator

**One line:** before choosing a threshold, measure how much the number moves
when you change nothing.

中文：訂門檻之前，先量「什麼都不改的時候這個數字會飄多少」。

### What happened

My regression tool flagged a prompt change as a regression: an embedding score
dropped 0.049 against a threshold of 0.03. Both numbers were guesses.

So I measured the noise floor: same prompt version, same models, same
temperature, 5 runs, nothing changed. The scores moved **0.058 to 0.121** between
identical runs. My threshold was 0.03. The tool had been reporting differences
smaller than its own measurement error.

Three things the measurement showed that I had assumed wrong:

1. **I had the metrics backwards.** I assumed the LLM judge was noisy (0.10) and
   embedding precise (0.03). The judge was rock-steady (0.00-0.05) and embedding
   wandered 2-4x more.
2. **Noise is per test case**, not per metric: 0.121 on one case, 0.058 on
   another. One global number is deaf for the quiet case or twitchy for the noisy one.
3. **Noise is also per prompt version.** A vaguer prompt produced 3x more
   variable scores. So "how much does this drift" depends on the thing being tested.

### The bug inside the measurement

My first measurement said the judge's spread was 0.65, suggesting a threshold of
0.78 - which would have made every regression undetectable forever.

One of the five runs had failed: the provider returned `finish_reason: "error"`,
the answer was a fragment, and the judge correctly scored that fragment 0.30. My
guard against broken generations only recognised the value `"length"`.

The fix was to stop enumerating failures and enumerate success instead: anything
that is not a normal `"stop"` is not a usable sample. **You will always miss a
failure mode you did not think of; you cannot miss the one success mode.**

中文：列舉「失敗有哪些」一定會漏掉沒想到的那個，列舉「成功長什麼樣」才不會。

### The second half: the baseline was one sample too

Fixing the threshold was only half. The baseline was still a single run, and five
identical runs scored 0.90 / 0.95 / 0.90 / 0.95 - so whichever finished last
decided the verdict, moving the difference across the threshold. Both sides now
pool by median.

---

## Lesson 3 — A bug can be invisible because the only code that reads the data is also the code that wrote it

**One line:** the query that used the broken column was self-consistent, so
nothing failed until something else read the same data.

中文：寫入和讀取是同一段程式碼，錯得很一致，所以測不出來。

### What happened

One row in my run table held two different time bases:

```
created_at       2026-09-21 16:26:22    <- local time
next_attempt_at  2026-09-21 08:31:31    <- UTC
```

`created_at` defaults to `datetime.now(timezone.utc)`, which is timezone-aware.
Written into a `timestamp without time zone` column, Postgres converts it to the
session timezone and drops the offset, so what lands is **local** time. When I
added the retry column later, I deliberately used a naive UTC value to avoid
aware/naive comparison errors, and stored **UTC**. Eight hours apart, in one row.

### Why no test caught it

The scheduler compared `next_attempt_at` against the same `_utcnow()` that wrote
it. Both sides were UTC, so claiming jobs worked perfectly and every test passed.
The bug only existed relative to *other* readers:

- any comparison across the two columns
- the dashboard, which received timestamps with no offset and let JavaScript's
  `Date()` read them as local time, displaying a retry 8 hours off

**A closed loop can be consistently wrong.** The write path and the read path
shared the same mistake, so they agreed with each other.

### How it was actually found

Not by a test. By someone asking what a status meant, which made me query the
table and read two columns side by side for the first time.

### The fix, and why that fix

`timestamptz` on every timestamp column, rather than standardising on naive UTC.
Both remove today's bug; only one prevents tomorrow's. With a plain `timestamp`
column, the next person to add a datetime field has to know the project's
convention and follow it. With `timestamptz`, the column type carries the
meaning and the database converts for you.

The migration's `USING` clauses differ per column, because the existing rows
genuinely differ - one set is local, the other UTC. That asymmetry is the whole
bug, written out in SQL.

中文：兩種修法都能解決當下的 bug，但只有 timestamptz 能防止下一次。

---

## Lesson 4 — "Is this error worth retrying?" is a question about the protocol, not about the prose

**One line:** matching on words in an error message is guessing; the status code
is the answer the protocol already gave you.

中文：錯誤訊息是給人看的，狀態碼才是協定給程式的答案。

My retry logic asked `"429" in str(e) or "rate" in str(e).lower()`. Both halves
fail, and I can show it rather than argue it:

- `"Failed to generate completion"` matches, because **gene-rate-d** contains
  "rate". So does "inaccurate". A one-off generation bug would be retried for
  five minutes.
- OpenRouter's real rate-limit message is `"Provider returned error"`, which
  contains neither "rate" nor "429". The rate limits I *did* catch were caught
  because the number happened to appear elsewhere in the serialised metadata.

The fix reads the HTTP status off the exception and retries `408, 409, 429` and
the `5xx` family. Anything without a status is retried only if it is a timeout or
a dropped connection, because those mean the request never received an answer at
all.

The distinction that matters: **retry what might be different next time.** A 429
or a 503 is about the moment. A 401, a 404, or a `TypeError` in my own code will
fail identically on every attempt, so retrying only delays the error and spends
quota I do not have.

---

## Lesson 5 — The judge is part of the measurement, so it gets checked like one

**One line:** a judge's scores look equally confident whether or not it can see
the defect, so the only way to know is to show it answers whose quality you
already know.

中文：裁判看不看得見錯，分數看起來一樣有自信。唯一的辦法是拿事先知道好壞的答案去測它。

### What happened

The default judge, `nex-agi/nex-n2.5-pro:free`, was delisted, and every judge
score in the app had silently started failing. Swapping in `openai/gpt-4.1`
fixed that - but "the judge returns numbers again" is not the same as "the
numbers mean something". In the side experiment (`experiments/version-comparison`)
a judge had scored a reply with a plausible false promise as highly as a careful
one, and nothing in its scores showed it.

So `scripts/check_judge.py` scores, per test case: the reference answer against
itself (should be ~1.0), the good answer three times (should agree with itself),
and seven known-bad answers, each the good answer plus exactly one defect.
A defect only counts as caught if the gap is larger than the judge's own noise
band (0.10) - the same ruler the regression check uses.

### The result (2026-11-05, gpt-4.1, $0.012)

**partial: 3 of 7 caught.** Basic checks all passed (reference 1.0, the same
answer 0.9 three times out of three).

| defect | good | bad | caught |
|---|---|---|---|
| direction flipped (x2) | 0.9 | 0.0 | yes |
| bad news left out | 0.9 | 0.2 | yes |
| wrong number (28% → 18%) | 0.9 | 0.9 | no |
| wrong count (once → twice) | 0.9 | 0.9 | no |
| claim the news never made | 0.9 | 0.9 | no |
| "hinted" turned into "announced" | 0.9 | 0.9 | no |

The four misses split into two different causes, and they need different fixes:

1. **The judge cannot see it.** The judge gets the reference answer, not the
   source news, and the reference contains neither "28%" nor "once". There is
   nothing to contradict the wrong number. No judge model would catch this with
   this prompt.
2. **The judge sees it and the prompt does not care.** For the made-up claim
   and the overstated certainty, the judge's own reason names the problem
   ("多補充了分析師下調目標價", "語氣較為確定") - and still gives 0.9, because
   the prompt only asks whether the answer *covers* the reference. Adding a
   claim or overstating one does not reduce coverage.

### What the app does with it

`failed` sets the judge metric aside (shown, but not deciding the verdict),
the same three-state logic as a judge that returned None. `partial` keeps the
judge in the verdict and lists its blind spots next to it on the dashboard,
because a biased judge still measures something real. The check is stored per
judge model + a hash of the judge prompt, so editing the prompt cannot inherit
an old result.

### Then I fixed the prompt, and the judge found mistakes in MY data

The fix gave the judge the source article and two explicit rules: penalise
anything the source does not support (wrong numbers, added claims, "may"
turned into "will"), and do not penalise a paraphrase. The trade-off I chose
knowingly: the metric changes from "does this match the reference" to "is
this faithful to the source and does it cover the reference".

Second run: all 7 defects caught - but the check came out **failed**, because
the reference answer scored 0.8 against itself. The judge was right. My
reference for tc001 said the stock fell "nearly 10%" (近一成); the source says
"nearly 8%". And my "good" answer for tc002 said the Fed "will" cut where the
source says it "may" - the exact overstatement I had planted as a defect. The
old judge, which never saw the source, could not have noticed either.

After fixing both: **validated, 7 of 7** ($0.0165). The narrowest catches (the
wrong number and the added claim) cleared the 0.10 band by only 0.10, so
"caught" here means "caught, not by much".

| run | judge prompt | result |
|---|---|---|
| 1 | reference only, asks about coverage | partial, 3 of 7 |
| 2 | + source, + faithfulness rules | failed: my reference answer was wrong |
| 3 | same, data fixed | validated, 7 of 7 |

The "reference against itself" check was meant to catch a broken judge. Its
first real catch was a broken reference answer. Both mean the same thing for
the verdict: something in the measurement is wrong, so do not trust it yet.

### Then the comparison it was all for (2026-11-05)

With the validated judge and a paid, provider-pinned generator, v1 and v2 were
re-run 6 times each (5 queued plus 1 from each overdue drift schedule), which
also re-measured the noise floor. About $0.03 in all.

**Verdict: v2 regressed, on tc002.** The judge fell from 1.0 to 0.7 against a
measured noise band of 0.05, and embedding fell by more than its band too.
The reason is visible in the answers: v1 wrote "暗示年內**可能**再降息"
(hinted it **may** cut), v2 wrote "暗示**將**再降息" (hinted it **will** cut) -
the overstatement planted as defect b6. tc001 stayed within noise.

So the regression this tool exists to catch is one the original judge could
not have caught: it never saw the source, and it only asked about coverage.
