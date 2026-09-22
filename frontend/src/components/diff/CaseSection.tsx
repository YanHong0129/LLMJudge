import type { CaseComparison, CaseOutput, Spread } from "../../lib/types";
import { MetricBand } from "./MetricBand";

interface Props {
  comparison: CaseComparison;
  stability?: Record<string, Spread>;
  outputs?: { baseline: CaseOutput | null; candidate: CaseOutput };
  baselineVersion: string;
  candidateVersion: string;
}

const METRIC_LABELS: Record<string, string> = {
  keyword: "Keyword match",
  llm_judge: "LLM judge",
  embedding: "Embedding similarity",
};

function formatDelta(delta: number | null) {
  if (delta === null) return "—";
  const sign = delta > 0 ? "+" : "";
  return `${sign}${delta.toFixed(3)}`;
}

function Answer({ label, sample }: { label: string; sample: CaseOutput | null }) {
  if (sample === null) return null;
  return (
    <div className="answer">
      <p className="answer-label">
        {label}
        <span className="answer-provenance">
          run {sample.run_id} · one of {sample.of_runs}
        </span>
      </p>
      <p className="answer-text">{sample.output}</p>
    </div>
  );
}

export function CaseSection({
  comparison,
  stability,
  outputs,
  baselineVersion,
  candidateVersion,
}: Props) {
  return (
    <section className="case" aria-labelledby={`case-${comparison.test_case_id}`}>
      <header className="case-head">
        <h3 id={`case-${comparison.test_case_id}`} className="case-id">
          {comparison.test_case_id}
        </h3>
        <span className={`verdict-tag verdict-${comparison.status}`}>
          {comparison.status}
        </span>
      </header>

      {comparison.note && <p className="case-note">{comparison.note}</p>}

      {outputs && (
        <div className="answers">
          <Answer label={baselineVersion} sample={outputs.baseline} />
          <Answer label={candidateVersion} sample={outputs.candidate} />
        </div>
      )}

      <ol className="metrics">
        {comparison.metrics.map((metric) => {
          const spread = stability?.[metric.metric];
          const lessStable =
            spread?.baseline_spread != null &&
            spread?.candidate_spread != null &&
            spread.candidate_spread > spread.baseline_spread * 1.5;

          return (
            <li key={metric.metric} className={metric.is_gate ? "metric" : "metric metric-diagnostic"}>
              <div className="metric-label">
                <span className="metric-name">{METRIC_LABELS[metric.metric] ?? metric.metric}</span>
                {!metric.is_gate && (
                  <span className="metric-role">reported only, never decides the verdict</span>
                )}
              </div>

              <MetricBand metric={metric} />

              <dl className="metric-figures">
                <div>
                  <dt>baseline</dt>
                  <dd>{metric.baseline?.toFixed(3) ?? "—"}</dd>
                </div>
                <div>
                  <dt>candidate</dt>
                  <dd>{metric.candidate?.toFixed(3) ?? "—"}</dd>
                </div>
                <div>
                  <dt>change</dt>
                  <dd className={metric.status === "regressed" ? "figure-regressed" : undefined}>
                    {formatDelta(metric.delta)}
                  </dd>
                </div>
                <div>
                  <dt>tolerance</dt>
                  <dd>
                    {metric.deadband?.toFixed(3) ?? "—"}
                    <span className={`band-source band-source-${metric.band_source}`}>
                      {metric.band_source === "measured" ? "measured" : "not measured yet"}
                    </span>
                  </dd>
                </div>
              </dl>

              {lessStable && (
                <p className="metric-stability">
                  Scores scatter more on the candidate: {spread!.baseline_spread!.toFixed(3)} →{" "}
                  {spread!.candidate_spread!.toFixed(3)} across repeated runs. Recorded, but it
                  does not affect the verdict.
                </p>
              )}
            </li>
          );
        })}
      </ol>
    </section>
  );
}
