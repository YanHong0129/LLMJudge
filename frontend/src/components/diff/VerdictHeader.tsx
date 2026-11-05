import type { Diff, Spend } from "../../lib/types";
import { JudgeCheckNote } from "./JudgeCheckNote";

const EXPLANATION: Record<Diff["status"], string> = {
  pass: "Nothing dropped further than these test cases drop on their own.",
  regressed: "At least one case scored worse than repeated runs can explain.",
  inconclusive: "Not enough was measured to call this either way.",
};

/**
 * What these runs cost to produce.
 *
 * A provider that reports nothing and a provider that reports zero are
 * different facts, so an unreported call is named rather than counted as free.
 * Showing $0.00 for calls nobody priced would be wrong in the flattering
 * direction.
 *
 * 中文：沒回報成本 ≠ 成本是零。顯示 $0 會讓數字往好看的方向錯。
 */
function describeSpend(spend: Spend): string {
  const calls = `${spend.calls} ${spend.calls === 1 ? "call" : "calls"}`;

  if (spend.tokens === null) {
    return `${calls}, cost not recorded`;
  }

  const tokens = `${spend.tokens.toLocaleString()} tokens`;
  const cost = spend.cost === null ? "cost not recorded" : `$${spend.cost.toFixed(4)}`;
  const gap =
    spend.unreported_calls > 0
      ? `, ${spend.unreported_calls} without a reported price`
      : "";

  return `${calls}, ${tokens}, ${cost}${gap}`;
}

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

      {diff.spend && (
        <p className="verdict-spend">
          {diff.baseline_version}: {describeSpend(diff.spend.baseline)} ·{" "}
          {diff.candidate_version}: {describeSpend(diff.spend.candidate)}
        </p>
      )}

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

      {diff.judge_check && <JudgeCheckNote check={diff.judge_check} />}

      {diff.confounders.length > 0 && (
        <p className="verdict-confounders">
          These settings changed too: {diff.confounders.join(", ")}. A score difference cannot be
          put down to the prompt, so the numbers below are diagnostic only.
        </p>
      )}
    </header>
  );
}
