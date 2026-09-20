-- 005_deadband_per_version.sql
--
-- A measured noise floor belongs to a prompt version, not just to a test case.
-- Measured on tc001: the judge spread across 5 identical runs was 0.05 under v1
-- and 0.15 under v2. The vaguer v2 prompt produces more variable answers, so a
-- threshold taken from v1 would flag differences that v2 generates on its own.
-- 中文：prompt 越模糊輸出越飄，雜訊是每個版本自己的性質，不能共用一個數字。
--
-- Existing rows were all measured from v1 runs, so they backfill to 'v1'.
--
-- Apply with: psql -d llmjudge_db -f migrations/005_deadband_per_version.sql

BEGIN;

ALTER TABLE metricdeadband
    ADD COLUMN IF NOT EXISTS prompt_version varchar NOT NULL DEFAULT 'v1';

ALTER TABLE metricdeadband
    ALTER COLUMN prompt_version DROP DEFAULT;

CREATE INDEX IF NOT EXISTS ix_metricdeadband_prompt_version
    ON metricdeadband (prompt_version);

COMMIT;
