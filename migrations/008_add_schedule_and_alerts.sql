-- 008_add_schedule_and_alerts.sql
--
-- Makes this an actual regression testing tool rather than something a human
-- remembers to run.
--
-- What a scheduled run is for: a prompt does not change on its own, so running
-- it daily is not testing the prompt. It is testing whether the MODEL changed
-- underneath it. Free model ids rotate and providers swap backends, so the same
-- prompt and the same model name can quietly start producing worse answers, and
-- nothing in the system would notice.
-- 中文：排程測的不是 prompt（它不會自己變），是底下的模型有沒有偷偷換掉。
--
-- baseline_until is the important column. Runs created before it are the
-- reference; runs after it are measured against it. It has to be frozen: if new
-- runs kept joining the baseline, the baseline would drift along with the model,
-- and slow drift - exactly the kind worth catching - would be invisible forever.
-- 中文：基準必須凍結，否則基準會跟著模型一起漂，緩慢的漂移永遠測不到。
--
-- Apply with: psql -d llmjudge_db -f migrations/008_add_schedule_and_alerts.sql

BEGIN;

CREATE TABLE IF NOT EXISTS promptschedule (
    id               serial PRIMARY KEY,
    prompt_name      varchar NOT NULL,
    prompt_version   varchar NOT NULL,
    prompt_template  varchar NOT NULL,
    interval_seconds integer NOT NULL DEFAULT 86400,
    next_run_at      timestamptz NOT NULL,
    baseline_until   timestamptz NOT NULL,
    enabled          boolean NOT NULL DEFAULT true,
    created_at       timestamptz NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_promptschedule_prompt_name ON promptschedule (prompt_name);
CREATE INDEX IF NOT EXISTS ix_promptschedule_next_run_at ON promptschedule (next_run_at);
CREATE INDEX IF NOT EXISTS ix_promptschedule_enabled ON promptschedule (enabled);

CREATE TABLE IF NOT EXISTS driftalert (
    id              serial PRIMARY KEY,
    run_id          integer NOT NULL REFERENCES run (id),
    prompt_name     varchar NOT NULL,
    prompt_version  varchar NOT NULL,
    test_case_id    varchar NOT NULL REFERENCES testcase (id),
    metric          varchar NOT NULL,
    baseline_score  double precision NOT NULL,
    candidate_score double precision NOT NULL,
    delta           double precision NOT NULL,
    deadband        double precision NOT NULL,
    band_source     varchar NOT NULL,
    detected_at     timestamptz NOT NULL,
    acknowledged    boolean NOT NULL DEFAULT false
);

CREATE INDEX IF NOT EXISTS ix_driftalert_run_id ON driftalert (run_id);
CREATE INDEX IF NOT EXISTS ix_driftalert_prompt_name ON driftalert (prompt_name);
CREATE INDEX IF NOT EXISTS ix_driftalert_detected_at ON driftalert (detected_at);
CREATE INDEX IF NOT EXISTS ix_driftalert_acknowledged ON driftalert (acknowledged);

COMMIT;
