/**
 * Without this, the axis is a mystery to anyone seeing it for the first time.
 * It is deliberately quiet: it explains the chart once and then gets out of the way.
 */
export function BandLegend() {
  return (
    <dl className="legend">
      <div className="legend-item">
        <dt><span className="legend-swatch legend-swatch-tolerance" /></dt>
        <dd>How far this case drifts on its own. A drop inside it proves nothing.</dd>
      </div>
      <div className="legend-item">
        <dt><span className="legend-swatch legend-swatch-guessed" /></dt>
        <dd>Same, but never measured — still a guess.</dd>
      </div>
      <div className="legend-item">
        <dt><span className="legend-swatch legend-swatch-below" /></dt>
        <dd>A drop this far is larger than repeated runs can explain.</dd>
      </div>
      <div className="legend-item">
        <dt><span className="legend-swatch legend-swatch-dot" /></dt>
        <dd>Where the candidate landed.</dd>
      </div>
    </dl>
  );
}
