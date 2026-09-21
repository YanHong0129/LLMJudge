# LLMJudge dashboard

Shows whether a prompt version regressed, and how much of the difference is
just noise.

The chart is the point: each metric is drawn on a score axis with the case's
measured tolerance as a band. A candidate inside the band is not evidence of
anything. A hatched band means that threshold has never been measured.

## Running it

Three processes, from the repository root:

```bash
# 1. API
source .venv/bin/activate
uvicorn app.main:app --port 8000

# 2. worker, which executes queued runs
PYTHONPATH=. python scripts/worker.py

# 3. this dashboard
cd frontend && npm run dev
```

Then open http://localhost:5173.

## Tests

```bash
npx playwright test
```

Screenshots every breakpoint the project supports (320 / 768 / 1024 / 1440),
checks for horizontal overflow, and verifies every chart carries a text
description for screen readers. It expects the API and dev server to be running,
because the dashboard is only meaningful against real data.
