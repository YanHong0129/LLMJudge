import type { CSSProperties } from "react";
import type { MetricComparison } from "../../lib/types";

/** Minimum window width, so a tiny tolerance still renders as a visible band. */
const MIN_WINDOW = 0.06;

interface Props {
  metric: MetricComparison;
}

/**
 * Plots one metric on a score axis.
 *
 * The point of the tool is that a drop smaller than the measurement error is
 * not evidence, so the tolerance is drawn as a region rather than implied by a
 * number in a column: the candidate either sits inside it or it does not.
 *
 * A measured tolerance is filled; a guessed one is hatched, so "this threshold
 * has actually been measured" is visible without reading anything.
 *
 * Laid out with CSS percentages rather than SVG: a stretched viewBox distorts
 * the marker into an ellipse, and the marker being round is the one thing that
 * has to survive any container width.
 * 中文：用 CSS 百分比而不是 SVG，因為 SVG 被拉寬時圓點會變成橢圓。
 */
export function MetricBand({ metric }: Props) {
  const { baseline, candidate, deadband } = metric;

  if (baseline === null || candidate === null || deadband === null) {
    return (
      <p className="band-missing">
        Not scored on {baseline === null ? "the baseline" : "the candidate"} side,
        so there is nothing to compare.
      </p>
    );
  }

  const floor = baseline - deadband;
  const span = Math.max(
    Math.abs(baseline - candidate) * 2.6,
    deadband * 3.2,
    MIN_WINDOW,
  );
  const centre =
    (Math.min(baseline, candidate, floor) + Math.max(baseline, candidate)) / 2;
  const lo = centre - span / 2;
  const hi = centre + span / 2;
  const at = (value: number) =>
    Math.min(100, Math.max(0, ((value - lo) / (hi - lo)) * 100));

  const style = {
    "--floor": `${at(floor)}%`,
    "--baseline": `${at(baseline)}%`,
    "--candidate": `${at(candidate)}%`,
  } as CSSProperties;

  return (
    <div
      className="band"
      style={style}
      role="img"
      aria-label={
        `${metric.metric}: baseline ${baseline.toFixed(3)}, ` +
        `candidate ${candidate.toFixed(3)}, tolerance ${deadband.toFixed(3)} ` +
        `(${metric.band_source}). Verdict: ${metric.status}.`
      }
    >
      <span className="band-below" />
      <span
        className={
          metric.band_source === "measured"
            ? "band-tolerance"
            : "band-tolerance band-tolerance-guessed"
        }
      />
      <span className="band-baseline" />
      <span
        className={
          metric.status === "regressed" ? "band-dot band-dot-regressed" : "band-dot"
        }
      />
    </div>
  );
}
