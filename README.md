# LLMJudge

Regression testing for LLM prompts, built around one claim:

> **A change smaller than your measurement error is not a change.**

Register test cases, run a prompt version against them, and the tool tells you
whether a new version actually got worse — or whether the score just moved the
way it moves anyway.

![The dashboard comparing two prompt versions](docs/dashboard.png)

---

## The problem it solves

Score a prompt twice, unchanged, and you get two different numbers. So when v2
scores lower than v1, you cannot tell a regression from noise — and a threshold
picked by intuition will report both.

This tool measures the noise first. Running the same version five times with
nothing changed produced:

| test case | metric | drift with nothing changed |
|---|---|---|
| tc001 | LLM judge | 0.05 |
| tc001 | embedding | **0.121** |
| tc002 | embedding | 0.058 |

The thresholds originally guessed were 0.10 for the judge and 0.03 for
embedding. Measurement showed **the guesses had the ordering backwards**: the
judge is the steady instrument, embedding the restless one, and the embedding
threshold was roughly 5× too tight. The first "regression" the tool reported was
a drop of 0.049 against a noise floor of 0.058 — a false alarm from a threshold
finer than the measurement.

Thresholds are now measured per test case **and** per prompt version, because
noise turned out to vary by both.

## Three scorers, deliberately not combined

| scorer | role |
|---|---|
| keyword match | **control group** — reported, never gates a release |
| LLM-as-judge | a different model from the generator, to avoid self-preference bias |
| embedding similarity | local sentence-transformers, no extra API calls |

Keyword match stays a control group because it is not merely coarse, it is
wrong: asked to summarise an earnings report, the model wrote **每股盈餘** —
which *is* EPS — and keyword match scored it 0.667 for missing the literal
string "EPS". The judge gave it 1.00 and named EPS in its reasoning.

That single result is the argument for having three scorers and for gating on
none of the dumb ones.

## Verdicts have three states

`pass` · `regressed` · `inconclusive`

`inconclusive` is not a nicety. A judge that fails to parse, a generation that
stops early, a model that changed between runs — all produce scores that look
like a regression and mean nothing. **"Not measured" is never promoted to
"measured and fine."**

A comparison is also refused outright when the generator, judge, judge prompt or
temperature differs between the two sides: the score difference cannot be
attributed to the prompt, so the tool declines rather than guessing. The judge
prompt is on that list because it changed once with the judge model unchanged,
and nothing noticed until a review traced it (`DESIGN.md` §17).

## Running it

```bash
cp .env.example .env          # add an OpenRouter key
createdb llmjudge_db && createdb llmjudge_test
for m in migrations/*.sql; do psql -d llmjudge_db -f "$m"; done

source .venv/bin/activate
uvicorn app.main:app --port 8000     # API
PYTHONPATH=. python scripts/worker.py # executes queued runs
cd frontend && npm run dev            # dashboard on :5173
```

`POST /runs` queues and returns `202` immediately — a run makes two provider
calls per test case and each may spend up to five minutes backing off, which is
not something an HTTP request can wait for.

## Architecture

```
app/evaluator.py     provider calls and the three scorers (eval_loop_v2.py in older notes)
app/regression.py    the verdict logic — pure, no DB, no network
app/noise.py         measures how much scores drift with nothing changed
app/worker.py        Postgres-backed job queue: leases, resumable retries
app/routers/         HTTP
frontend/            React + TypeScript dashboard
migrations/          every schema change, with why it was needed
```

`regression.py` deliberately depends on nothing. All of the judgement lives
there and can be read, tested and argued about without a database.

## Tests

```bash
python -m unittest discover -s tests -t .                 # backend, all of tests/
python -m unittest discover -s experiments/version-comparison  # experiment scripts
cd frontend && npx playwright test                        # visual
```

213 backend tests (75 of them need the `llmjudge_test` database), 107 tests
for the experiment scripts, and 7 frontend tests: layout at 320/768/1024/1440
plus accessibility and form-validation checks. The frontend tests read real
data, so the API must be running. No test calls a paid API.

The suite was checked by **mutation testing**, not by passing: 29 deliberate
bugs were injected one at a time — boundary flips, reordered precedence, dropped
filters — and the suite had to fail for each. It found a real gap on the first
pass, where the API tests mocked a whole layer and a dropped column went
unnoticed.

Where a test guards a constant, it asserts the **relationship** rather than the
value — that retry attempts outlast the deadline, that a claim lease outlasts
the longest possible run — so tuning a number cannot silently disable its guard.

## What it does not do

- five samples support a **range, not a p-value**, and the reports say so
- `NOISE_MARGIN = 1.2` is a judgement call, not a measurement; it is the one
  arbitrary number left and it is labelled as such in the code
- a drop in *consistency* is recorded but never gated on
- token cost is recorded; budgets and spend limits are not implemented

## Notes

`DESIGN.md` records every design decision, the alternatives rejected, and what
each choice costs. `LESSONS.md` covers the bugs that only appeared once
real calls were made — including a noise measurement contaminated by one broken
run, which inflated the suggested threshold 13× and would have made the tool
permanently blind.
