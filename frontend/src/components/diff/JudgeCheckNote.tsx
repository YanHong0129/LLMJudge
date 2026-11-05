import type { JudgeCheck, JudgeCheckStatus } from "../../lib/types";

const SUMMARY: Record<JudgeCheckStatus, string> = {
  validated: "Judge checked: it scored every known-bad answer clearly lower than the good one.",
  partial: "Judge checked, with blind spots: it did not separate these defects from a good answer.",
  failed:
    "Judge failed its basic checks, so its scores are shown but do not decide the verdict.",
  unchecked:
    "Judge not checked: nothing shows yet that it can tell a good answer from a bad one.",
};

/**
 * How far the judge's scores can be trusted, next to the verdict they feed.
 *
 * Silent when the judge is validated, like a passing metric: only a problem
 * earns colour. The blind spots are listed rather than summarised, because
 * "missed 2 defects" does not tell a reader which differences the judge
 * metric cannot see.
 *
 * 中文：通過就不上色，跟通過的指標一樣。盲點逐條列出，因為「漏了 2 個」
 * 說不出裁判看不見的是哪一種差異。
 */
export function JudgeCheckNote({ check }: { check: JudgeCheck }) {
  const missed = check.missed ?? [];

  return (
    <div className={`judge-check judge-check-${check.status}`}>
      <p className="judge-check-summary">
        {SUMMARY[check.status]} <span className="judge-check-model">{check.judge_model}</span>
      </p>
      {check.status === "partial" && missed.length > 0 && (
        <ul className="judge-check-missed">
          {missed.map((m) => (
            <li key={m.item_id}>{m.defect}</li>
          ))}
        </ul>
      )}
    </div>
  );
}
