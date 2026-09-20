-- 004_add_metric_deadband.sql
--
-- Stores a measured noise floor per test case per metric (approach C).
--
-- Per case, because measurement showed noise is a property of the case rather
-- than of the metric: with nothing changed across 5 runs, tc001's embedding
-- score moved 0.121 while tc002's moved 0.058.
--
-- The configuration columns exist for the same reason compare_runs refuses to
-- compare runs whose model changed: a threshold measured under one generator
-- does not describe a different generator's noise. A stored deadband is only
-- used when the runs being compared share the configuration it was measured under.
-- 中文：量到的門檻只在當時那組設定下成立，換模型就不能用，所以設定要跟著一起存。
--
-- Apply with: psql -d llmjudge_db -f migrations/004_add_metric_deadband.sql

BEGIN;

CREATE TABLE IF NOT EXISTS metricdeadband (
    id              serial PRIMARY KEY,
    test_case_id    varchar NOT NULL REFERENCES testcase (id),
    metric          varchar NOT NULL,
    deadband        double precision NOT NULL,
    observed_spread double precision NOT NULL,
    n_samples       integer NOT NULL,
    gen_model       varchar NOT NULL,
    judge_model     varchar NOT NULL,
    gen_temperature double precision NOT NULL,
    measured_at     timestamp NOT NULL
);

CREATE INDEX IF NOT EXISTS ix_metricdeadband_test_case_id ON metricdeadband (test_case_id);
CREATE INDEX IF NOT EXISTS ix_metricdeadband_metric ON metricdeadband (metric);

COMMIT;
