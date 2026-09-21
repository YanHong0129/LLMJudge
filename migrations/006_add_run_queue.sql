-- 006_add_run_queue.sql
--
-- Turns the run table into the job queue.
--
-- POST /runs used to do the work inline, so an HTTP request could sit for
-- minutes: a single API call is allowed up to 5 minutes of retrying, and a run
-- makes 2 calls per test case. Browsers give up long before that, leaving the
-- caller with no result and no idea whether the work succeeded.
--
-- Postgres is the queue rather than Redis/Celery: the volume is tiny, the
-- status machine already exists, and keeping the queue in the same database as
-- the data means claiming a job and recording its result share one transaction.
-- 中文：量很小，而且 run.status 狀態機本來就有了，用現成的 Postgres 當佇列
-- 不用多一個服務，claim 和寫結果還能在同一個交易裡。
--
-- Apply with: psql -d llmjudge_db -f migrations/006_add_run_queue.sql

BEGIN;

ALTER TABLE run
    ADD COLUMN IF NOT EXISTS attempts integer NOT NULL DEFAULT 0;

ALTER TABLE run
    ADD COLUMN IF NOT EXISTS next_attempt_at timestamp;

ALTER TABLE run
    ADD COLUMN IF NOT EXISTS last_error varchar;

-- Workers poll for claimable work with this exact pair of columns.
CREATE INDEX IF NOT EXISTS ix_run_next_attempt_at ON run (next_attempt_at);
CREATE INDEX IF NOT EXISTS ix_run_status_next_attempt
    ON run (status, next_attempt_at);

COMMIT;
