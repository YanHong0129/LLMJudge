-- 012_add_judge_prompt_sha.sql
--
-- Records which judge prompt scored each run, and which one each noise band was
-- measured under, so both can take part in the confounder rule.
--
-- Why: on 2026-11-05 the judge prompt changed from "does the output cover the
-- reference" to "is it faithful to the source and does it cover the reference",
-- with the judge model (openai/gpt-4.1) unchanged. The confounder check only
-- looked at gen_model, judge_model and gen_temperature, so a baseline scored
-- under the old instructions could be compared against a candidate scored
-- under the new ones, and bands measured under the old ones were reused. The
-- judgecheck table already keyed on the prompt fingerprint (migration 011);
-- runs and bands did not.
-- 中文：11/05 換了裁判 prompt、沒換裁判模型，舊的比較條件完全沒察覺。
--
-- Backfill. The judge prompt is a constant in app/evaluator.py and has had
-- exactly two texts, so a row's fingerprint follows from when it was made:
--
--   b4d25716a70d  coverage only                 until 2026-11-05 20:45:56 +08:00
--   49b6948d336a  source + faithfulness rules   from  2026-11-05 20:45:56 +08:00
--
-- The boundary is the commit that changed the prompt (5d567b9 in the public
-- history). It was checked against llmjudge_db rather than assumed: no run was
-- created between 2026-09-24 and 20:50 that evening (run 639), and run 639's
-- judge reasons cite the source text and faithfulness, which only the new
-- prompt asks about. The judgecheck rows carry the same two fingerprints.
-- 中文：裁判 prompt 只有過兩個版本，所以可以用建立時間回填。分界點有對過實際資料。
--
-- One caveat, stated rather than hidden: runs 620-634 (2026-09-16 to
-- 2026-09-20 15:58) predate the first commit, so the exact prompt text they
-- used is not in version control. Their stored judge reasons all assess
-- coverage of the reference answer, consistent with b4d25716a70d. They were
-- also scored by nex-agi/nex-n2.5-pro:free, so judge_model already keeps them
-- out of any comparison with today's runs.
-- 中文：620-634 號 run 早於第一個 commit，文字無法逐字證明，但裁判理由都是在講
-- 「涵蓋」，而且它們用的是另一個裁判模型，本來就不會跟現在的 run 比。
--
-- Apply BEFORE the judge prompt is changed again: rows created after that
-- change would otherwise be backfilled with the wrong fingerprint.
--
-- Apply with: psql -d llmjudge_db -f migrations/012_add_judge_prompt_sha.sql

BEGIN;

ALTER TABLE run ADD COLUMN IF NOT EXISTS judge_prompt_sha varchar;
UPDATE run
    SET judge_prompt_sha = CASE
        WHEN created_at < '2026-11-05 20:45:56+08:00' THEN 'b4d25716a70d'
        ELSE '49b6948d336a'
    END
    WHERE judge_prompt_sha IS NULL;
ALTER TABLE run ALTER COLUMN judge_prompt_sha SET NOT NULL;
CREATE INDEX IF NOT EXISTS ix_run_judge_prompt_sha ON run (judge_prompt_sha);

ALTER TABLE metricdeadband ADD COLUMN IF NOT EXISTS judge_prompt_sha varchar;
UPDATE metricdeadband
    SET judge_prompt_sha = CASE
        WHEN measured_at < '2026-11-05 20:45:56+08:00' THEN 'b4d25716a70d'
        ELSE '49b6948d336a'
    END
    WHERE judge_prompt_sha IS NULL;
ALTER TABLE metricdeadband ALTER COLUMN judge_prompt_sha SET NOT NULL;

COMMIT;
