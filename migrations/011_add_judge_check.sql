-- 011_add_judge_check.sql
--
-- Stores whether a judge passed app.judge_check: scored against answers whose
-- quality is known in advance before its scores are trusted.
--
-- Keyed by judge model AND a fingerprint of the judge prompt, like
-- metricdeadband is keyed by its configuration: a check run with one prompt
-- says nothing about another, and editing the prompt must not silently inherit
-- an old "validated".
-- 中文：檢驗結果只對「那個模型 + 那段 prompt」成立，改了 prompt 不能沿用舊的結果。
--
-- report is the full result as JSON, so a "partial" can be read back as which
-- defects the judge did not see.
--
-- Apply with: psql -d llmjudge_db -f migrations/011_add_judge_check.sql

BEGIN;

CREATE TABLE IF NOT EXISTS judgecheck (
    id               serial PRIMARY KEY,
    prompt_name      varchar NOT NULL,
    judge_model      varchar NOT NULL,
    judge_prompt_sha varchar NOT NULL,
    status           varchar NOT NULL,
    note             varchar NOT NULL DEFAULT '',
    report           json,
    n_calls          integer NOT NULL,
    cost             double precision,
    checked_at       timestamptz NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_judgecheck_prompt_name ON judgecheck (prompt_name);
CREATE INDEX IF NOT EXISTS ix_judgecheck_judge_model ON judgecheck (judge_model);
CREATE INDEX IF NOT EXISTS ix_judgecheck_judge_prompt_sha ON judgecheck (judge_prompt_sha);
CREATE INDEX IF NOT EXISTS ix_judgecheck_checked_at ON judgecheck (checked_at);

COMMIT;
