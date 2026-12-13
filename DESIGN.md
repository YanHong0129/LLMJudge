# Design log — LLMJudge

Design decisions in the order they were made: what was chosen, the
alternatives rejected, and what each choice costs. Sections are dated and
describe the project at that point; later sections supersede earlier ones (the
placeholder deadbands in §2, for example, are replaced by measured ones in §10).
File names are as they were then: `eval_loop_v2.py` is now `app/evaluator.py`,
and the tests have since moved into `tests/`.
中文：依時間記錄的設計決策；後面的章節會取代前面的。舊檔名見上。

> Repo language note: code comments, docstrings and docs are English, with a
> `中文:` gloss on the parts that carry real design reasoning. Two things stay
> Chinese on purpose: the `TEST_CASES` data and the `judge_prompt` string in
> `eval_loop_v2.py` — the eval content is Chinese, and translating the judge
> prompt would change scoring behaviour.
> 中文：程式碼註解改英文，難的地方留中文對照。測資和 judge prompt 不翻。

## Core decisions (2026-09-16)

The first set of decisions, all shipped:

| Decision | Choice |
|---|---|
| Generation temperature | **Pin it at 0.7 and record it** (not the provider default) |
| Run-level verdict | **Any single regressed case fails the run**; improvements elsewhere do not cancel it out |
| Inconclusive roll-up | **regressed wins**; no regression but something inconclusive → the whole run is inconclusive |
| Metric rule inside a case | **Either gate metric dropping fails the case** (judge OR embedding, not both) |
| Partial run on failure | **Run gets a status column**; partial results are kept, the attempt is marked `failed`, diffs skip it |
| Retry/backoff | **Capped exponential backoff + jitter + a total deadline** (`RETRY_DEADLINE_SECONDS = 300`) |
| Truncated generation | **The case is `inconclusive`**, not scored - same argument as a judge returning None |

Schema gaps closed, regression logic written and exposed as an endpoint.
`python -m unittest test_api test_regression test_eval_loop test_noise test_worker test_schedule test_prompt_template` → **170 tests OK** (1 skipped).

---

## 1. Schema, provenance and regression logic (2026-09-16)

### Schema / provenance
- `eval_loop_v2.py`
  - added `GEN_TEMPERATURE = 0.7`, passed explicitly by `run_case()` (it previously set nothing and inherited the provider default)
  - `score_llm_judge()` now returns `finish_reason` and `raw`, **keeping `raw` on success as well as failure**
- `app/models.py` — `Run.gen_temperature`, `RunResult.judge_finish_reason`, `RunResult.judge_raw`
- `migrations/001_add_run_provenance.sql` — already applied to `llmjudge_db`
  - deliberately does `DROP DEFAULT` after adding the column: a DB-level default would let a forgetful write path silently record 0.7, which is the drift this is meant to prevent
- `app/routers/runs.py` — `RunCreate.gen_temperature` is settable per request, defaulting to 0.7

### Regression detection
- `app/regression.py` — pure functions, no DB, no API calls
- `app/routers/diff.py` — `GET /runs/diff?prompt_name=X&baseline=v1&candidate=v2`
- `test_regression.py` — 11 tests covering the three states, non-cancellation, confounders, keyword granularity
- `test_api.py` — 3 more endpoint tests (regression detected, model change, 404)

### Fixed in passing
- the known `ResourceWarning: psycopg connection deleted while still open` in teardown (`engine.dispose()` in `tearDownModule`)

---

## 2. What the decision logic looks like now

```
compare case by case (never average - averaging gets diluted by N)
  └─ per-metric deadband
       keyword     1/len(keywords)   <- discrete; 2 keywords means 0.5 per step
       llm_judge   0.10              <- PLACEHOLDER
       embedding   0.03              <- PLACEHOLDER
  └─ only llm_judge / embedding are gates; keyword is report-only diagnostics
  └─ case verdict = roll-up of gate metrics (regressed > inconclusive > pass)
run verdict = roll-up of all cases (same precedence)
before comparing, check gen_model / judge_model / gen_temperature;
  any change -> the whole comparison is inconclusive
```

WARNING: `DEADBAND_LLM_JUDGE` and `DEADBAND_EMBEDDING` are **guesses, not
measurements**. This is stated in the code comments too.

---

## 3. Plan at this point (2026-09-16)

All four were done later: §10, §15 (cost), §11, §12.

1. **Approach C: measure the noise floor.** Re-run the same prompt version k
   times with nothing changed, observe the spread, and replace those two
   constants in `app/regression.py` with the measured values. The decision logic
   itself does not change.
   - Honest limit: 3 cases × 3 runs = 9 samples. That supports reporting a
     spread, **not a p-value**.
   - Precondition is now met (temperature is pinned and recorded).
   - Cost: k× API calls, and the free tier's 20 req/min will hurt → discuss
     together with item 2.
2. **Cost / rate-limit management.**
   `response.usage` is still not captured, so cost tracking needs another column
   first. **Deliberately not bundled into this schema change**, because
   it should be decided alongside the multi-model comparison budget strategy.
3. **Async jobs** (core): scheduling, retry count, what state a failure lands in,
   how it gets reported.
4. React frontend (accessory; can be built directly).

---

## 4. Open at this point (2026-09-16)

- How to measure the deadbands (same thing as item 1 in section 3).
- Whether to keep the mutation-testing harnesses in the repo as `scripts/`, and
  whether to move to a real mutation tool (`mutmut` / `cosmic-ray`) that
  generates mutations from the AST instead of a hand-written list.
- `POST /runs` is still synchronous. The `status` column was built as the state
  machine async jobs will need, so retries/scheduling can build on it.
- **The project was not in git yet.** Three of the bugs above, plus an editor
  overwriting `eval_loop_v2.py` mid-edit, all had to be recovered by hand. It
  has been in git since.


---

## 6. Test suite (49 tests) and how it was verified

```
test_regression.py   20  pure decision logic, no DB, no network
test_eval_loop.py    24  judge JSON parsing, generation contract, retry/backoff/deadline,
                         keyword match, service mapping, missing-key handling
test_api.py          20  real HTTP + real Postgres; OpenRouter mocked, never called
```

**Verified by mutation testing, not by passing.** A suite that is green against a
broken implementation is worse than no suite. 29 deliberate bugs were injected
one at a time (boundary flips, sign flips, precedence reordering, dropped
filters, discarded columns) and the suite had to fail for each.
中文：測試會過不代表測試有用，所以用 mutation testing 反過來驗證測試本身。

That process found a real gap: the API tests mock `evaluate_test_case` wholesale,
so `app/eval_service.py` dropping `judge_raw` entirely went undetected. Closed by
`TestEvalServiceMapping` in `test_eval_loop.py`, which mocks the eval_loop_v2
primitives instead of the service.

The harnesses (`mutate.py`, `mutate2.py`, `mutate3.py`) were kept outside the repo
and were later lost; see §12.

### What is still NOT tested
- `score_embedding_similarity` — it is a thin wrapper over sentence-transformers;
  testing it mostly tests the library
- the deadband **values** themselves; no test can validate a guessed constant
  (that is what approach C is for)
- concurrent runs of the same prompt version


---

## 7. First contact with the live API (stage 1 smoke test)

Both original model IDs were **dead** - exactly as the warning at the top of
`eval_loop_v2.py` predicted. Replacements, chosen by testing rather than by
reading model cards:

| role | model | why |
|---|---|---|
| generator | `google/gemma-4-31b-it:free` | handles Chinese financial text; not reasoning-first |
| judge | `nex-agi/nex-n2.5-pro:free` | different family (self-preference bias); parses JSON reliably; fewest tokens of the working candidates |

**Update 2026-11-05:** `nex-agi/nex-n2.5-pro:free` was delisted, so every judge
score failed. The judge is now `openai/gpt-4.1` (paid), checked with
`scripts/check_judge.py` before use - see `app/judge_check.py`.
The generator is now the paid `google/gemma-4-31b-it`, pinned to Novita bf16
(`GEN_PROVIDERS` in `eval_loop_v2.py`): the free pool could not finish five
runs per version for a noise floor.

`z-ai/glm-5.2:free` was tried as generator first and rejected: it is a reasoning
model that spent all 300 tokens on `reasoning` and returned `content: None`.

### Three things the live API taught us that mocks could not

**1. `max_tokens=200` was truncating every candidate judge.**
All four returned `finish_reason="length"` with empty or half-written JSON
(`nex-agi` literally returned `'{"score":'`). Modern free models emit a reasoning
preamble billed against `max_tokens`. Raised to `JUDGE_MAX_TOKENS = 1200`; three
of five candidates then parsed fine.
**The `judge_finish_reason` column paid for itself on day one**: `length` across
the board said "raise the budget", not "rewrite the prompt".

**2. `run_case()` crashed on a None response.** It returned
`response.choices[0].message.content` directly, which is `None` for a model that
spends its budget reasoning - `TypeError: argument of type 'NoneType' is not
iterable` inside keyword scoring. Now returns `{"output", "finish_reason"}`, and
`gen_finish_reason` is persisted (migration 003). Coercing to `""` would have
been worse than crashing: keyword 0 + judge ~0 reads as a catastrophic prompt
regression when the prompt never changed.

**3. Keyword match failed exactly where it was designed to fail.** On tc001 the
generator wrote 每股盈餘 - which *is* EPS in Chinese. Keyword match scored 0.667
against the literal string "EPS"; the judge scored 1.00 and named EPS in its
reason, embedding scored 0.9383.
中文：關鍵字比對在這裡完全失效，而另外兩個 scorer 都抓到了 - 這正是這個專案要證明的事。
This is the project's whole thesis, measured rather than argued, and it is
concrete evidence that gating releases on keyword match would be harmful.

### Measured judge variance

The same output, scored by three different judges at temperature 0:

| judge | score |
|---|---|
| nemotron-3-super-120b | 0.86 |
| nex-n2.5-pro | 0.95 |
| ling-3.0-flash-fin | 0.95 |

A 0.09 spread from switching judge model alone, against a `DEADBAND_LLM_JUDGE`
of 0.10. Changing judges moves the score about as much as the entire regression
threshold - which justifies treating `judge_model` as a confounder, and is
further evidence the deadband must be measured rather than guessed.

### Rate limiting is real, not theoretical

tc002 hit `429 upstream_provider_shared_pool` on the free Gemma pool. The
existing backoff fired four times (2.0s, 2.6s, 4.2s, 8.5s) and still gave up.
That is ~15s of total patience against a shared pool - see the open decision below.



---

## 8. Three bugs the live API found that code review did not

All three were invisible to the 60+ mocked tests and to reading the code. They
only appeared when something real ran.
中文：這三個 bug 靠讀 code 和 mock 測試都看不出來，只有真的跑起來才會現形。

**1. Dead model IDs duplicated in two places.** `RunCreate` in
`app/routers/runs.py` hardcoded its own copy of the gen/judge model IDs. When the
free IDs rotated, the constants in `eval_loop_v2.py` were updated and the request
schema was not - so every default run requested a retired model and got a 404.
Fixed by having the schema defaults reference the constants, pinned by
`TestNoDuplicatedModelConfig`.

**2. The test suite was wiping the production database.** `tearDown` deletes
every row in `run`, `runresult` and `testcase`, and the suite pointed at
`llmjudge_db`. One test run after a real evaluation would have destroyed history
that costs real API calls (and real waiting, under a shared rate limit) to
regenerate. Tests now point at `llmjudge_test` via `TEST_DATABASE_URL`.

**3. `run_case()` crashed on a None response** - see section 7.

### What DID work, first time, under real failure

When the 404 hit, `POST /runs` marked both runs `failed`, returned 502 with a
count of how many cases had scored, kept the partial results, and `GET /runs/diff`
returned 404 rather than inventing a verdict from failed attempts. The failure
design behaved exactly as specified without being exercised for real beforehand.

### Retry policy as built

```
max_retries  8      caps requests fired at an already-saturated pool
max_delay    60s    stops the exponential growing into absurd single waits
deadline     300s   caps total wall-clock time per call
```
The deadline exists so "how long can one call take" is a number someone can state,
rather than a product of the other two that changes silently when either is edited.
中文：deadline 讓「最多等多久」講得出一個數字，而不是另外兩個參數相乘的副作用。

**This makes the synchronous `POST /runs` untenable at scale**: N cases x 2 calls
x up to 300s is an HTTP request nobody can wait on. It is the strongest argument
yet for the async job queue.



---

## 9. First real v1 -> v2 diff (2026-09-20)

Real model output, real scores, real verdict:

```
RUN VERDICT: REGRESSED   confounders=[]
  tc001: PASS         judge 0.900 -> 0.850 (-0.050, band 0.100)
                      embedding 0.815 -> 0.867 (+0.052)
  tc002: REGRESSED    judge 1.000 -> 1.000 ( 0.000)
                      embedding 0.838 -> 0.790 (-0.049, band 0.030)
```

v2's vaguer prompt ("請非常簡短地描述這則新聞") dropped 今年 and 可能 from the
tc002 summary - the time frame and the hedge, both present in the reference.
Embedding caught that; the judge scored both 1.00 and missed it. A real argument
for keeping more than one scorer.

**But the verdict is not trustworthy yet.** The drop is 0.049 and the measured
same-configuration embedding spread is 0.0496. This is exactly the false
positive predicted before the run: the deadband (0.03) is finer than the
measurement error. The verdict also depends entirely on the metric rule -
"either gate metric" gives REGRESSED, "both must drop" gives PASS, on identical
data.
中文：判定結果落在雜訊範圍內，這就是 deadband 沒量過造成的假陽性。

**Approach C is now the blocking next step**, not an improvement.

### Also fixed
A provider can return 200 with `choices: None` (observed once on nemotron, the
next identical call succeeded). `response.choices[0]` turned that into an opaque
`TypeError` from inside scoring. Now `EmptyResponseError`, named and tested.

**Open:** should an empty response be retried? It looks transient, but the retry
decorator only retries rate limits, and widening what counts as retryable is a
strategy decision rather than a tweak.



---

## 10. Approach C done: the deadbands are measured (2026-09-20)

10 runs total, 5 per version, same configuration throughout.

### Decisions taken during it

| Decision | Choice |
|---|---|
| Sample size | 5 repeats per version, both cases |
| Spread -> threshold | largest observed same-config drop x 1.2 margin |
| Threshold scope | per case AND per version (both turned out to matter) |
| Which version's noise | the wider of baseline and candidate |
| Baseline point | median of every completed run of that version, both sides |
| Zero measured spread | floored at one judge step (0.05) |
| Stability drop | reported in the diff payload, never gated on |

### What the measurements showed

**The guessed constants had the ordering backwards.** The judge is the steady
instrument (spread 0.00-0.05 on v1), embedding the restless one (0.058-0.121).
The original guesses were judge 0.10 / embedding 0.03.

**Noise is per case.** tc001's embedding moved 0.121 between identical runs,
tc002's moved 0.058 - a factor of two.

**Noise is also per prompt version.** tc001's judge spread was 0.05 under v1 and
0.15 under v2. A vaguer prompt produces more variable answers.
中文：prompt 越模糊，輸出越不穩定。

**One broken run inflated everything 13x.** Run 628 returned
`gen_finish_reason='error'`, the answer was a fragment, the judge scored it 0.30,
and the measured judge spread went from 0.05 to 0.65 - a suggested threshold of
0.78, which would have made every regression undetectable. The guard only knew
the value `"length"`. It now checks for "not a normal stop" instead: enumerating
failure modes misses the one you did not think of, enumerating success does not.

**A single run cannot be a baseline.** tc001's five identical v1 runs scored
0.90/0.95/0.90/0.95 on the judge, so whichever finished last decided the
verdict, moving the delta between -0.05 and -0.10 either side of a 0.06 band.
Both sides now pool by median.

### Final verdict on v1 -> v2

```
VERDICT: REGRESSED      baseline=5 runs   candidate=5 runs
  tc001: PASS        judge 0.925 -> 0.850 (-0.075)  band 0.1800
  tc002: REGRESSED   embed 0.889 -> 0.790 (-0.099)  band 0.0694
  stability: tc001 judge spread 0.05 -> 0.15 (recorded, not gated)
```

tc002 is a real regression: it survives the most conservative threshold rule.
tc001 is not claimed as one, because -0.075 cannot be separated from v2's own
0.15 wobble - but the stability table keeps that wobble visible.

### Known limitations

- n=5 supports a range, **not a p-value**
- `NOISE_MARGIN = 1.2` is a judgement call, not a measurement - it is the one
  arbitrary number left, and it is labelled as such in the code
- bands were measured from **single-run** spreads but are applied to **medians**,
  which are steadier; the bands are therefore conservative (errs towards missing
  small regressions, not towards inventing them)
- a stability drop is recorded but never gated on
- `create_all()` does not migrate: the test database silently kept an old schema
  until migrations were applied to it too. Tests should run migrations.



---

## 11. Async jobs (2026-09-21)

`POST /runs` no longer does the work. It queues and returns **202** with a
`run_id`; a worker process executes it; the client polls `GET /runs/{run_id}`.

### Decisions

| Decision | Choice |
|---|---|
| Queue | **Postgres**, not Redis/Celery |
| Failure | **auto-retry, resuming only the cases with no result yet** |
| Notification | **DB only**, the client polls |

**Why Postgres as the queue.** The volume is two test cases, the `run.status`
machine already existed, and claiming a job and writing its result share one
transaction. `SELECT ... FOR UPDATE SKIP LOCKED` is what makes it safe with
several workers: each locks the row it takes and others skip past rather than
blocking or double-claiming. At this volume Celery would be a liability: one
more service to run and monitor, for no gain.
中文：量很小，狀態機也已經有了，用現成的 Postgres 就好。

**Why retries resume rather than restart.** Run 624 scored tc001 and then died on
tc002. Those calls were already paid for, and on a shared free tier they are
expensive to repeat. The worker skips cases that already have a result for that
run, and each case commits as it completes so the progress is durable.

The configuration is pinned on the run row, so a resumed run keeps the models it
started with even if the defaults changed in between.

**Retry timing.** Job-level backoff starts at 60s and doubles, capped at 1 hour,
with 5 attempts total. It sits on top of the per-call backoff in
`eval_loop_v2` (up to 5 minutes), because an immediate job-level retry would
just hit the same saturated pool.

**The status machine grew a state:** `queued -> running -> completed | failed`,
and a failing run with attempts left goes back to `queued` with
`next_attempt_at` set. Diffs only ever pool `completed` runs, so a run waiting
to retry cannot pollute a verdict.

### Also
- `last_error` stores only the exception type; the full provider error goes to
  the log, because upstream error text can carry request details
- route order matters: `diff` is registered before `runs`, or `/runs/{run_id}`
  swallows the literal `/runs/diff` and rejects it as a non-integer id
- `scripts/worker.py` runs the loop; tests call `app.worker.drain()` so they
  exercise the real worker path rather than a fake

---

## 12. Dashboard (2026-09-21)

`frontend/` - React + TypeScript + Vite, no UI framework. 71 kB of JS gzipped,
2 kB of CSS.

**The chart is the argument.** Every conventional way to show this is a table of
scores with an arrow. Since the tool's whole claim is that a drop smaller than
the measurement error is not a drop, the tolerance is drawn as a *region* and the
candidate either sits inside it or outside it. Two things are legible without
reading a number: a measured tolerance is filled while a guessed one is hatched,
and keyword match is visibly demoted because it never decides a verdict.
中文：容差帶用畫的，不是欄位裡的數字；量過的是實心，沒量過的是斜線。

Colour is semantic only - a passing metric gets none, so one red marker is
impossible to miss.

### Worth knowing
- the axis is CSS percentages, not SVG: a stretched `viewBox` turns the round
  marker into an ellipse at some widths, and it was doing exactly that
- CORS lists development origins explicitly rather than `*`
- `frontend/tests/visual.spec.ts` screenshots 320/768/1024/1440, asserts no
  horizontal overflow, and checks every chart carries an `aria-label`
- it expects the API and worker to be running; `frontend/README.md` has the
  three commands

### Still open
- no scheduler: "run the suite daily and alert on a drop" does not exist yet
- the mutation-testing harnesses were lost (they lived outside the repo) and
  were never rebuilt into `scripts/`



---

## 13. Two bugs the queue exposed (2026-09-21)

Both surfaced from one question: "does `running` also mean waiting to retry?"
It does not - and checking the answer showed the data disagreeing with itself.

### Fixed: one row, two time bases (migration 007)

```
run 635  created_at      2026-09-21 16:26:22   <- local time
         next_attempt_at 2026-09-21 08:31:31   <- UTC
```

`created_at` defaults to `datetime.now(timezone.utc)`, an **aware** value.
Written to a `timestamp without time zone` column, Postgres converted it to the
session timezone and dropped the offset, so it stored **local** time. The
worker's `_utcnow()` returned a **naive UTC** value, so `next_attempt_at` stored
**UTC**. On this machine that is 8 hours apart inside a single row.
中文：aware 值寫進沒有時區的欄位會被轉成本地時間；naive UTC 寫進去就是 UTC。同一列兩種基準。

**Why it stayed invisible.** The claim query compared `next_attempt_at` against
`_utcnow()` - both UTC, so claiming worked correctly and no test failed. What
was actually broken was everything else: any comparison across the two columns,
and the dashboard, which received timestamps with no offset and let JavaScript
read them as local time, showing a retry 8 hours out.

**The fix** is `timestamptz` everywhere rather than standardising on naive UTC,
so the column type carries the meaning and a future writer cannot reintroduce
the mix by passing an aware value to one column and a naive one to another. The
`USING` clauses in migration 007 differ per column on purpose, because the
existing rows differ: local-time columns are reinterpreted in
`Asia/Kuala_Lumpur`, the UTC column as UTC.

**Pinned by tests**, because this is exactly the kind of bug that comes back:
`test_the_two_columns_agree_on_what_now_means` fails if the drift between the
two columns of one row is over a minute, and `test_created_at_is_serialised_with_a_timezone`
fails if the API ever serves a timestamp without an offset.

### Fixed: a dead worker no longer orphans its run

```
run 635  status=running  attempts=2      (no worker process alive)
```

`claim_next_run` only looked at `queued`, so a run whose worker was killed stayed
`running` forever with nothing able to reclaim it. A worker that is killed cannot
tidy up after itself, so the claim has to expire on its own.
中文：worker 被砍掉沒辦法自己收尾，所以租約必須會自己過期。

**A lease, reusing `next_attempt_at`.** Claiming sets the column to
`now + LEASE_SECONDS`, and the claim query takes either a queued run that is due
**or** a running run whose lease has passed. No new column, and the claim stays
one indexed comparison. The column means two things - a retry time while
`queued`, a lease deadline while `running` - which never overlap because they
belong to different statuses. A `running` row with no lease at all is treated as
abandoned: every claim sets one, so a row without one predates this and nobody
is coming back to finish it.

**`LEASE_SECONDS = 1800`, and the number is not arbitrary.** It has to outlast
the longest a run can legitimately take, or a worker still working has its job
taken and both score the same cases:
`cases x 2 calls x RETRY_DEADLINE_SECONDS = 2 x 2 x 300 = 1200s`.
`test_the_lease_outlasts_the_longest_possible_run` fails if that stops holding,
so growing a prompt past a handful of cases cannot silently break it.

**Taking over an expired claim counts as an attempt.** The reason is poison
pills: if a particular run is what kills the worker, not counting the takeover
makes it loop forever, burning API quota on each pass before crashing again.
The cost is that pressing Ctrl+C on a worker costs that run one of its five
attempts.
中文：如果是某筆資料本身讓 worker 死掉，不計數就會變成無限迴圈。



---

## 14. Retry decides on status codes, not on words (2026-09-22)

The old rule was `"429" in str(e) or "rate" in str(e).lower()`. It was wrong in
both directions, and both directions are demonstrable:

```
會重試  'Failed to generate completion'     <- "geneRATEd" contains "rate"
會重試  'Inaccurate response format'        <- so does "inaccuRATE"
不重試  'Provider returned error'           <- OpenRouter's actual 429 message
```

A transient bug in generation would be retried for five minutes, while the real
rate-limit message matches neither pattern. The 429s that *were* caught were
caught because the status happened to appear elsewhere in the serialised
metadata.
中文：假陽性和假陰性同時存在，而且能實際印出來給人看。

Now `is_retryable()` reads the HTTP status off the exception - directly, or from
a nested `response` - and retries `{408, 409, 429, 500, 502, 503, 504}`. An
exception with no status at all is retried only when it is a timeout or a
dropped connection, because those mean the request never got an answer. A 401,
a 404 or a `TypeError` in our own code fails the same way every time, so
retrying just delays the error and spends quota.

Verified against real `openai` exception types, including the
`InternalServerError` 504 that actually occurred with an upstream 429 beneath it.



---

## 15. Scheduled runs and drift detection (2026-09-22)

### What a scheduled run is actually for

A prompt does not change on its own, so running it every day is **not** testing
for prompt regression. It is testing whether the **model** changed underneath
it. Free model ids rotate and providers swap backends, so the same prompt and
the same model name can quietly start producing worse answers - and the
confounder rule will not flag it, because the model *string* is identical.
中文：排程測的不是 prompt（它不會自己變），是底下的模型有沒有偷偷換掉。

That is the one failure this project is uniquely positioned to catch, and it was
the last missing piece of "regression testing tool".

### Decisions

| Decision | Choice |
|---|---|
| What a scheduled run compares against | the same version's **frozen** historical baseline |
| Scheduling | a `promptschedule` table, checked by the worker it already polls with |
| Alerting | a `driftalert` row; the dashboard reads it |

### The part that makes or breaks it: `baseline_until`

Runs created **before** that instant are the reference; runs after it are
measured against it.

The baseline has to be frozen. If new runs kept joining it, the baseline would
drift along with the model, and **slow drift - the kind most worth catching -
would be invisible forever**. `test_runs_after_the_freeze_never_join_the_baseline`
builds exactly that trap: three old runs at 0.90, five newer ones at 0.60, and a
new run at 0.60. Pooling the newer runs would move the median to 0.60 and make
today look fine; the test fails if that happens.
中文：基準必須凍結，否則基準會跟著模型一起漂，緩慢的漂移永遠測不到。

### Other choices worth knowing

- **No catch-up.** `next_run_at` advances from *now*, not from the missed due
  time. A worker offline for a week runs once on its return rather than seven
  times into a rate-limited free tier.
- **An empty baseline is reported, not ignored.** `POST /schedules` returns how
  many runs the baseline contains, because a schedule with nothing behind it
  runs happily forever and can never detect anything - a silent no-op is worse
  than an error.
- **Acknowledging an alert keeps the row.** Deleting would lose the history, and
  "how often did this month regress" is one of the few questions this tool is
  uniquely able to answer.
- Drift detection reuses `compare_runs`, so it inherits the confounder check,
  the truncation handling and the three-state verdict for free.

### Live

```
v1: baseline frozen at 5 completed runs, next run 2026-09-23
v2: baseline frozen at 5 completed runs, next run 2026-09-23
```

### The dashboard shows alerts

A banner above the verdict, with the page's only heavy border, because a model
that changed underneath you invalidates whatever the verdict was about to say.

The wording is the point. The obvious reading of a score drop is "someone
changed the prompt", and that is the one thing it cannot be here - the prompt
and the model name are identical to the baseline's. The banner says so outright,
which is the difference between the alert being useful and it sending someone to
read a diff containing nothing.
中文：看到分數掉第一反應是「誰改了 prompt」，但這裡正好不可能是那個，所以要講明白。

Acknowledging keeps the row. Alerts are ordered by time then id, because alerts
from one run share a timestamp and would otherwise shuffle between requests.

### Both prompts are shown with the verdict

`GET /runs/diff` returns `baseline_template` and `candidate_template`, taken
from the runs themselves, and the dashboard prints them under the verdict. A
verdict about text nobody can see is not much use - the difference between those
two lines is the cause of everything below them.

This also removed a second copy of the templates. The frontend had its own
hardcoded map, which is the same duplication that broke the model ids: change
the template and "Run v1 again" would quietly queue a run with text nobody uses
any more. It now reads the template from the most recent run of that version.
中文：前端本來自己抄了一份 template，跟之前 model id 抄兩份是同一類問題。

### Cost is recorded (migration 009)

`runresult` now carries tokens, reasoning tokens and cost for both the
generation and the judge call. Without them, "what does one run cost" and "is
this model cheaper for the same quality" are unanswerable, and comparing models
on cost is half of what a multi-model tool is for.

`reasoning_tokens` is stored separately from the total on purpose: it is the
number that explains a truncation. A model can spend its whole budget thinking
and return nothing, which looks identical to a badly written prompt until you
see where the tokens went - one generation in this project did exactly that,
325 reasoning tokens against a 300 budget.

Nullable, because `0.0` (free) and `None` (the provider did not say) are
different facts and must not collapse into each other.
中文：0.0 是免費，None 是 provider 沒講，不能混為一談。

**Budgets and spend limits are deliberately not implemented.** At the current
scale a whole day of runs costs a fraction of a cent, and on free models the
reported cost is 0.0 - a limit would be guarding against something that cannot
happen yet, and it would need another guessed constant to do it. The trigger to
revisit is a paid model, a much larger test suite, or an unattended schedule
running against a paid model.
中文：現在一整天跑下來不到一分錢，訂上限是在擋一個不會發生的事，而且又要再猜一個常數。

What is implemented instead is **making cost visible**: `GET /runs/diff` returns
a `spend` summary per side and the dashboard prints it under the verdict. You
feel the cost before you need a limit.

An unreported cost is named, never counted as zero. A provider that says nothing
and a provider that says zero are different facts, and adding them together
makes the number quietly wrong in the flattering direction.

### The answers are shown with the scores

Each case prints the baseline and candidate text above its metrics, because
reading the two sentences usually explains the verdict faster than any number.
tc002 makes the point: v1 wrote 年內可能再次降息, v2 wrote 將再降息 - the time
frame and the hedge, both dropped.

**Scores can be averaged; sentences cannot.** The score is a median across runs,
so the text has to come from one specific run. `aggregate_results` picks the run
whose embedding score sits closest to the median, so the words on screen belong
to a typical run rather than a lucky or unlucky one, and the UI labels it
"run 629 · one of 5" rather than implying it is the whole story.
中文：分數可以取中位數，句子不行。所以挑分數最接近中位數的那一次，並標明是幾次裡的一次。

A run whose generation broke can never be the representative - its text is a
fragment and would misrepresent the version. That is visible in the live data:
tc001's baseline says "one of 4" while tc002's says "one of 5", because run 628
is excluded.

### Still open
- a single scheduled run is one noisy sample against a pooled baseline; the
  measured deadband absorbs that, but it is worth saying out loud



---

## 16. Users can write their own prompts (2026-09-24)

The dashboard has a form for writing a prompt and queueing a run of it, so
different phrasings can be compared on the same test cases. The backend already
accepted an arbitrary `prompt_template`; what was missing was the UI - and three
guards that only become reachable once a human can type into that field.

### The three traps, two of them silent

**1. A prompt with no `{input}` formats to itself.**
```python
"用一句話總結這篇股票新聞".format(input=news)  ->  "用一句話總結這篇股票新聞"
```
The model is asked to summarise an article it was never given, invents one, and
every score is computed on the invention. **Nothing raises.** Now a 422.
中文：模型收不到測資卻照樣被打分，而且完全不會報錯。

**2. Any other placeholder raises `KeyError` inside the worker** - loud, but only
after the run is queued. Now rejected before queueing.

**3. Reusing a version name for different text pooled two prompts into one
median.** The pooling key is (prompt_name, version, models, temperature); the
template was never part of it. That was safe only while templates were fixed by
convention, and typing into a form breaks the convention immediately. Now a 409.
Re-running a version with the *same* text still works, because that is how a
version accumulates samples.

### Error messages are the feature here

The API's messages say what to change ("must contain {input}, which is where
each test case's text is inserted"), and the frontend shows them verbatim rather
than replacing them with something generic. For a field where the failure is
silent, the message is the only thing standing between the user and scores
measured on an invented answer.


---

## 17. The judge prompt is part of the configuration (2026-12-10)

Found by reviewing the project against CS329Z Lecture 15 (LLM-as-judge) and the
"judge decays silently" field note, not by a failure.

### The gap

`CONFOUNDING_FIELDS` was `gen_model, judge_model, gen_temperature`. On
2026-11-05 the judge prompt changed from "does it cover the reference" to "is it
faithful to the source and does it cover the reference" - same model,
`openai/gpt-4.1`. Under the new prompt tc002's v2 answer ("may cut" written as
"will cut") scores 0.7; under the old one the planted defect b6, the same
overstatement, scored 0.9 (`LESSONS.md` Lesson 5). That is a change of
ruler, and the tool had no way to see it:

- a baseline scored under the old prompt could be compared against a candidate
  scored under the new one, and the drop reported as a regression
- noise bands measured under the old prompt were reused for the new one
- the dashboard's judge-check badge looked up *today's* prompt, so it could say
  "validated" next to runs scored by a prompt that only got "partial"

It did not bite in practice: the 2026-11-05 comparison re-ran both versions and
re-measured the bands after the change. It would have bitten the first time
someone compared against an older run. `JudgeCheck` already keyed on the prompt
fingerprint (`LESSONS.md` Lesson 5, migration 011); runs and bands did not.
中文：11/05 換了裁判 prompt、沒換模型，比較條件完全沒察覺。當時剛好兩邊都重跑，
所以沒出事；只要有人拿舊 run 當基準就會誤報。

### Decisions

- **`judge_prompt_sha` on `Run` and `MetricDeadband`, and in
  `CONFOUNDING_FIELDS`.** No default value on the model: a default is how a
  setting stops being recorded without anyone noticing.
- **One list for the diff route and the worker.** Their four filters are now
  built from `CONFOUNDING_FIELDS` (`same_config` for queries, `config_of` for
  rows already loaded). Before, there were five hand-written copies of the
  triple. One remains: `scripts/measure_noise.py` filters on today's constants
  rather than on a run, so a new field has to be added there too.
- **Stamped by the server, never taken from the request.** There is one judge
  prompt, the one in `app.evaluator`. A caller-supplied fingerprint would be a
  claim about a prompt that does not exist here.
- **The worker re-checks before scoring and fails, not retries, on a mismatch.**
  A run queued (or half-scored) before a judge prompt edit would otherwise be
  scored by the new prompt under the old fingerprint, or mix both in one run.
  Retrying would run the same code again; the fix is to queue the version anew.
- **The badge shows the check for the run's prompt**, and the response now says
  which fingerprint that was.

### Backfilling the old rows (migration 012)

The prompt has had exactly two texts, so a row's fingerprint follows from when
it was made: `b4d25716a70d` before 2026-11-05 20:45:56 +08:00, `49b6948d336a`
after. The boundary was checked against the data rather than assumed: run 639
(20:50) was the first run after the change, and its judge reasons cite the
source and faithfulness, which only the new prompt asks about. On a copy of
`llmjudge_db` the split lands exactly on runs 639-650 and bands 13-20.

Runs 620-634 predate the first commit, so their exact prompt text cannot be
proven. Their reasons all assess coverage of the reference, consistent with the
old prompt, and they used another judge model, so they are excluded from any
current comparison anyway. The migration says so rather than pretending.

### Verified

11 new tests; each part of the fix was then broken on purpose (dropped from the
confounder list, worker guard removed, wrong fingerprint stamped by the API or by
the scheduler, badge reading today's prompt, the four queries ignoring it) and
every one of the 9 mutations failed the suite.

### Still not recorded

The same class of gap remains for two settings that are not stored on a run:
the generator's provider routing (`GEN_PROVIDERS`, commented as "treat a change
like a model change") and the embedding model. Same fix when they matter.

## Reminders

- `source .venv/bin/activate` before running anything
- the deadbands 0.10 / 0.03 in §2 were placeholders; §10 replaced them with
  measured values
