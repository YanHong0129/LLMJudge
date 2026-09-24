import type { RunListEntry } from "../../lib/types";
import { NewPromptForm } from "./NewPromptForm";

interface Props {
  runs: RunListEntry[];
  onQueue: (version: string) => void;
  queueing: string | null;
  startingTemplate: string;
  onCreate: (version: string, template: string) => Promise<string | null>;
}

function retryHint(run: RunListEntry["run"]) {
  if (run.status === "queued" && run.next_attempt_at) {
    const due = new Date(run.next_attempt_at);
    return `retry ${due.toLocaleTimeString()}`;
  }
  if (run.status === "failed") return `gave up after ${run.attempts}`;
  if (run.attempts > 1) return `attempt ${run.attempts}`;
  return "";
}

export function RunsPanel({ runs, onQueue, queueing, startingTemplate, onCreate }: Props) {
  const versions = [...new Set(runs.map((entry) => entry.run.prompt_version))].sort();
  const recent = runs.slice(-8).reverse();

  return (
    <aside className="runs" aria-labelledby="runs-heading">
      <h2 id="runs-heading" className="runs-heading">Runs</h2>

      <div className="runs-actions">
        {versions.map((version) => (
          <button
            key={version}
            type="button"
            className="run-button"
            onClick={() => onQueue(version)}
            disabled={queueing !== null}
          >
            {queueing === version ? `Queueing ${version}…` : `Run ${version} again`}
          </button>
        ))}
      </div>

      <NewPromptForm startingTemplate={startingTemplate} onSubmit={onCreate} />

      <table className="runs-table">
        <thead>
          <tr>
            <th scope="col">Run</th>
            <th scope="col">Version</th>
            <th scope="col">State</th>
          </tr>
        </thead>
        <tbody>
          {recent.map(({ run }) => (
            <tr key={run.id}>
              <td className="cell-data">{run.id}</td>
              <td className="cell-data">{run.prompt_version}</td>
              <td>
                <span className={`run-state run-state-${run.status}`}>{run.status}</span>
                {retryHint(run) && <span className="run-hint">{retryHint(run)}</span>}
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      <p className="runs-footnote">
        A queued run waits for the worker. Start it with{" "}
        <code>python scripts/worker.py</code>.
      </p>
    </aside>
  );
}
