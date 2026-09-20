-- 003_add_gen_finish_reason.sql
--
-- The generation side had the same blind spot the judge side had.
-- run_case() returned response.choices[0].message.content directly. On a model
-- that spends its whole token budget on a reasoning preamble that value is None,
-- which crashed keyword scoring with an opaque TypeError. Coercing it to "" is
-- worse: keyword scores 0, the judge scores near 0, and the run looks like a
-- catastrophic prompt regression when the prompt never changed.
--
-- finish_reason is the only thing that separates "the prompt got worse" from
-- "the answer was cut off".
-- 中文：generation 被截斷時，分數會看起來像 prompt 大幅退步，但 prompt 根本沒動。
-- 只有 finish_reason 分得出這兩件事。
--
-- Apply with: psql -d llmjudge_db -f migrations/003_add_gen_finish_reason.sql

BEGIN;

ALTER TABLE runresult
    ADD COLUMN IF NOT EXISTS gen_finish_reason varchar;

COMMIT;
