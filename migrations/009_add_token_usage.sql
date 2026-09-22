-- 009_add_token_usage.sql
--
-- Records what each call cost. Without it, "what does one evaluation run cost"
-- and "is this model cheaper than that one for the same quality" are both
-- unanswerable - and comparing models on cost is half the point of a
-- multi-model comparison tool.
-- 中文：沒有這些欄位，就答不出「跑一次多少錢」，也沒辦法比較模型的性價比。
--
-- reasoning_tokens is separate from the total on purpose. It is the number that
-- explains a truncation: a model can spend its entire budget thinking and
-- return no content, which looks identical to a badly written prompt until you
-- see where the tokens went. One generation in this project did exactly that.
--
-- Nullable, because a provider may not report usage, and "did not say" is not
-- the same as "cost nothing" - a free model reports 0.0.
--
-- Apply with: psql -d llmjudge_db -f migrations/009_add_token_usage.sql

BEGIN;

ALTER TABLE runresult ADD COLUMN IF NOT EXISTS gen_tokens integer;
ALTER TABLE runresult ADD COLUMN IF NOT EXISTS gen_reasoning_tokens integer;
ALTER TABLE runresult ADD COLUMN IF NOT EXISTS gen_cost double precision;
ALTER TABLE runresult ADD COLUMN IF NOT EXISTS judge_tokens integer;
ALTER TABLE runresult ADD COLUMN IF NOT EXISTS judge_reasoning_tokens integer;
ALTER TABLE runresult ADD COLUMN IF NOT EXISTS judge_cost double precision;

COMMIT;
