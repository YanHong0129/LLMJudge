-- 010_split_token_counts.sql
--
-- Splits the token totals into input and output.
--
-- Input and output are priced differently - $0.09 and $0.34 per million on the
-- current generator, roughly 4x apart - so a total alone cannot be turned back
-- into a cost. 1000 tokens might be $0.00009 or $0.00034 depending on which way
-- they went.
-- 中文：輸入輸出價差快 4 倍，只有總和換算不回成本。
--
-- Stored even though OpenRouter reports `cost` directly, because a provider
-- that does not report cost would leave nothing to compute it from. And unlike
-- a score, a token count cannot be recovered later: the call is over, and there
-- is nobody left to ask what it used.
--
-- The rows written before this migration keep NULL here. That is not a bug to
-- backfill - it is the honest record that those calls were made before anyone
-- was counting.
--
-- Apply with: psql -d llmjudge_db -f migrations/010_split_token_counts.sql

BEGIN;

ALTER TABLE runresult ADD COLUMN IF NOT EXISTS gen_prompt_tokens integer;
ALTER TABLE runresult ADD COLUMN IF NOT EXISTS gen_completion_tokens integer;
ALTER TABLE runresult ADD COLUMN IF NOT EXISTS judge_prompt_tokens integer;
ALTER TABLE runresult ADD COLUMN IF NOT EXISTS judge_completion_tokens integer;

COMMIT;
