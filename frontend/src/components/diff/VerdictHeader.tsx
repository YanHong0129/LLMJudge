import type { Diff } from "../../lib/types";

const EXPLANATION: Record<Diff["status"], string> = {
  pass: "Nothing dropped further than these test cases drop on their own.",
  regressed: "At least one case scored worse than repeated runs can explain.",
  inconclusive: "Not enough was measured to call this either way.",
};

export function VerdictHeader({ diff }: { diff: Diff }) {
  return (
    <header className="verdict">
      <p className="verdict-versions">
        <span className="version">{diff.baseline_version}</span>
        <span aria-hidden="true" className="verdict-arrow"> to </span>
        <span className="version">{diff.candidate_version}</span>
      </p>

      <h2 className={`verdict-word verdict-${diff.status}`}>{diff.status}</h2>
      <p className="verdict-explanation">{EXPLANATION[diff.status]}</p>

      <p className="verdict-evidence">
        Pooled from {diff.baseline_runs_pooled}{" "}
        {diff.baseline_runs_pooled === 1 ? "run" : "runs"} of {diff.baseline_version} and{" "}
        {diff.candidate_runs_pooled}{" "}
        {diff.candidate_runs_pooled === 1 ? "run" : "runs"} of {diff.candidate_version}, by median.
      </p>

      <dl className="prompts">
        <div className="prompt">
          <dt className="prompt-version">{diff.baseline_version}</dt>
          <dd className="prompt-text">{diff.baseline_template}</dd>
        </div>
        <div className="prompt">
          <dt className="prompt-version">{diff.candidate_version}</dt>
          <dd className="prompt-text">{diff.candidate_template}</dd>
        </div>
      </dl>

      {diff.confounders.length > 0 && (
        <p className="verdict-confounders">
          These settings changed too: {diff.confounders.join(", ")}. A score difference cannot be
          put down to the prompt, so the numbers below are diagnostic only.
        </p>
      )}
    </header>
  );
}
