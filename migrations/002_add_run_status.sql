-- 002_add_run_status.sql
--
-- Why this migration exists:
-- POST /runs commits the Run row before it starts scoring. If scoring raises on
-- case 3 of 3 - a rate limit is the realistic cause - the run row was already
-- committed with no results attached. _latest_run would then keep selecting that
-- empty run as the newest version, so every diff against it returned
-- "inconclusive" until a human noticed and re-ran it.
--
-- A status column separates "this version scored fine" from "this attempt died",
-- which lets the diff skip failed attempts while keeping the partial results that
-- were already paid for. Free-tier rate limits make discarding successful calls
-- genuinely expensive.
-- 中文：跑到一半失敗的 run 會污染 diff，加 status 讓 diff 跳過失敗的嘗試，
-- 同時保留已經花掉 API 額度換來的部分結果。
--
-- Apply with: psql -d llmjudge_db -f migrations/002_add_run_status.sql

BEGIN;

-- Existing rows predate the failure tracking and all completed successfully,
-- so backfill them as 'completed'.
ALTER TABLE run
    ADD COLUMN IF NOT EXISTS status varchar NOT NULL DEFAULT 'completed';

-- Same reasoning as migration 001: drop the DB-level default so a write path
-- that forgets to set a status fails loudly instead of silently claiming success.
-- 中文：拿掉 DB 預設，忘記設 status 時要大聲失敗，不能默默宣稱成功。
ALTER TABLE run
    ALTER COLUMN status DROP DEFAULT;

CREATE INDEX IF NOT EXISTS ix_run_status ON run (status);

COMMIT;
