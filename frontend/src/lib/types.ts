export type Verdict = "pass" | "regressed" | "inconclusive";

/** "measured" means the threshold came from repeated runs; "default" means it is still a guess. */
export type BandSource = "measured" | "default";

export interface MetricComparison {
  metric: string;
  baseline: number | null;
  candidate: number | null;
  delta: number | null;
  deadband: number | null;
  status: Verdict;
  is_gate: boolean;
  band_source: BandSource;
  note: string;
}

export interface CaseComparison {
  test_case_id: string;
  status: Verdict;
  metrics: MetricComparison[];
  note: string;
}

export interface Spread {
  baseline_spread: number | null;
  candidate_spread: number | null;
}

export interface CaseOutput {
  output: string;
  run_id: number | null;
  of_runs: number;
}

export interface Spend {
  calls: number;
  tokens: number | null;
  cost: number | null;
  unreported_calls: number;
}

/** Whether the judge passed app/judge_check.py: "unchecked" means it never ran. */
export type JudgeCheckStatus = "validated" | "partial" | "failed" | "unchecked";

export interface MissedDefect {
  item_id: string;
  defect: string;
}

export interface JudgeCheck {
  status: JudgeCheckStatus;
  judge_model: string;
  checked_at?: string;
  note?: string;
  missed?: MissedDefect[];
}

export interface Diff {
  baseline_version: string;
  candidate_version: string;
  baseline_template: string;
  candidate_template: string;
  status: Verdict;
  confounders: string[];
  cases: CaseComparison[];
  note: string;
  baseline_runs_pooled: number;
  candidate_runs_pooled: number;
  stability: Record<string, Record<string, Spread>>;
  outputs: Record<string, { baseline: CaseOutput | null; candidate: CaseOutput }>;
  spend: { baseline: Spend; candidate: Spend };
  judge_check: JudgeCheck;
}

export type RunStatus = "queued" | "running" | "completed" | "failed";

export interface Run {
  id: number;
  prompt_name: string;
  prompt_version: string;
  prompt_template: string;
  gen_model: string;
  judge_model: string;
  gen_temperature: number;
  status: RunStatus;
  attempts: number;
  next_attempt_at: string | null;
  last_error: string | null;
  created_at: string;
}

export interface RunListEntry {
  run: Run;
  results: unknown[];
}

export interface DriftAlert {
  id: number;
  run_id: number;
  prompt_name: string;
  prompt_version: string;
  test_case_id: string;
  metric: string;
  baseline_score: number;
  candidate_score: number;
  delta: number;
  deadband: number;
  band_source: BandSource;
  detected_at: string;
  acknowledged: boolean;
}
