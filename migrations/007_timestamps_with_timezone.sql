-- 007_timestamps_with_timezone.sql
--
-- The table had two different time bases in it.
--
-- `created_at` defaults to datetime.now(timezone.utc), an aware value. Written
-- into a `timestamp without time zone` column, Postgres converted it to the
-- session timezone and dropped the offset, so those rows hold LOCAL time.
-- `next_attempt_at` was written by the worker's _utcnow(), a naive UTC value,
-- so those rows hold UTC. On this machine that is an 8 hour discrepancy inside
-- one row.
-- 中文：同一張表兩個時間基準。created_at 存的是本地時間，next_attempt_at 存的是 UTC。
--
-- The claim query happened to be correct, because both sides of its comparison
-- came from _utcnow(). What was wrong: any comparison across the two columns,
-- and the dashboard, which received timestamps with no offset and let
-- JavaScript read them as local time - showing a retry 8 hours off.
--
-- timestamptz rather than standardising on naive UTC: the column type then
-- carries the meaning, so a future writer cannot reintroduce this by passing an
-- aware value to one column and a naive one to another.
-- 中文：改用 timestamptz，讓欄位型別自己帶著語意，下次別人寫錯也不會又混在一起。
--
-- The USING clauses differ on purpose, because the existing rows differ:
-- local-time columns are interpreted in the zone they were written in
-- (Asia/Kuala_Lumpur); the UTC column is interpreted as UTC. If this database
-- is ever restored somewhere with another timezone, that literal is what needs
-- changing.
--
-- Apply with: psql -d llmjudge_db -f migrations/007_timestamps_with_timezone.sql

BEGIN;

ALTER TABLE run
    ALTER COLUMN created_at TYPE timestamptz
    USING created_at AT TIME ZONE 'Asia/Kuala_Lumpur';

ALTER TABLE run
    ALTER COLUMN next_attempt_at TYPE timestamptz
    USING next_attempt_at AT TIME ZONE 'UTC';

ALTER TABLE metricdeadband
    ALTER COLUMN measured_at TYPE timestamptz
    USING measured_at AT TIME ZONE 'Asia/Kuala_Lumpur';

COMMIT;
