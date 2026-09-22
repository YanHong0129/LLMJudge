import type { DriftAlert } from "../../lib/types";

const METRIC_LABELS: Record<string, string> = {
  keyword: "keyword match",
  llm_judge: "the LLM judge",
  embedding: "embedding similarity",
};

interface Props {
  alerts: DriftAlert[];
  onAcknowledge: (id: number) => void;
  busy: number | null;
}

/**
 * Shown when a scheduled run scored below its frozen baseline.
 *
 * The wording matters more than usual here. The obvious reading of a drop is
 * "someone changed the prompt", and that is the one thing it cannot be: the
 * prompt and the model name are identical to the baseline's. Saying so is the
 * difference between this being useful and it sending someone to read a diff
 * that contains nothing.
 *
 * 中文：看到分數掉，第一反應會是「誰改了 prompt」，但這裡正好不可能是那個。
 * 講清楚這件事，才不會害人去看一份根本沒有差異的 diff。
 */
export function AlertBanner({ alerts, onAcknowledge, busy }: Props) {
  if (alerts.length === 0) return null;

  const versions = [...new Set(alerts.map((alert) => alert.prompt_version))];

  return (
    <section className="alerts" aria-labelledby="alerts-heading">
      <h2 id="alerts-heading" className="alerts-heading">
        {versions.join(" and ")} scored below {versions.length > 1 ? "their" : "its"}{" "}
        frozen baseline
      </h2>
      <p className="alerts-lede">
        The prompt and the model name are unchanged from the baseline, so this is the
        model itself producing different answers than it used to.
      </p>

      <ul className="alerts-list">
        {alerts.map((alert) => (
          <li key={alert.id} className="alert">
            <p className="alert-what">
              <span className="alert-case">{alert.test_case_id}</span>{" "}
              {METRIC_LABELS[alert.metric] ?? alert.metric} fell from{" "}
              <span className="alert-figure">{alert.baseline_score.toFixed(3)}</span> to{" "}
              <span className="alert-figure">{alert.candidate_score.toFixed(3)}</span>,
              past a tolerance of{" "}
              <span className="alert-figure">{alert.deadband.toFixed(3)}</span>
              {alert.band_source === "default" && " (not measured yet)"}.
            </p>
            <p className="alert-when">
              Run {alert.run_id} · {new Date(alert.detected_at).toLocaleString()}
            </p>
            <button
              type="button"
              className="alert-ack"
              onClick={() => onAcknowledge(alert.id)}
              disabled={busy !== null}
            >
              {busy === alert.id ? "Acknowledging…" : "Acknowledge"}
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}
