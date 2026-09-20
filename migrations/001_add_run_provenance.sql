-- 001_add_run_provenance.sql
--
-- Why this migration exists:
-- RunResult started life as a data contract designed for printing a table to a
-- terminal, and that contract was carried into the DB unchanged. An output
-- contract written for human eyes is not the same thing as a data contract
-- written to be queried weeks later. The three missing columns only hurt once
-- you start comparing versions:
--
--   run.gen_temperature            sampling setting unrecorded -> a score change
--                                  cannot be attributed to the prompt
--   runresult.judge_finish_reason  truncated judge vs malformed judge used to
--                                  look identical in the DB
--   runresult.judge_raw            the original text was discarded on successful
--                                  parse -> re-scoring means paying for the API
--                                  calls again
--
-- This has to run BEFORE measuring the noise floor (approach C). Otherwise the
-- baseline is measured against a setting that was never recorded, and has to be
-- measured all over again.
-- 中文：必須在量雜訊底線之前跑完，否則 baseline 要重來。
--
-- Apply with: psql -d llmjudge_db -f migrations/001_add_run_provenance.sql

BEGIN;

ALTER TABLE run
    ADD COLUMN IF NOT EXISTS gen_temperature double precision NOT NULL DEFAULT 0.7;

-- Drop the default immediately. Leaving it in place would let any write path
-- that forgets to pass a temperature silently record 0.7 — which is exactly the
-- undetectable configuration drift this migration exists to prevent. The
-- application layer must pass the value explicitly.
-- 中文：留著 DB 預設會讓忘記帶值的寫入路徑靜默塞 0.7，正是要防的設定漂移。
ALTER TABLE run
    ALTER COLUMN gen_temperature DROP DEFAULT;

ALTER TABLE runresult
    ADD COLUMN IF NOT EXISTS judge_finish_reason varchar;

ALTER TABLE runresult
    ADD COLUMN IF NOT EXISTS judge_raw varchar;

COMMIT;
