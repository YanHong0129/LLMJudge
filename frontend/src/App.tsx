import { useCallback, useEffect, useMemo, useState } from "react";
import {
  acknowledgeAlert,
  fetchDiff,
  fetchOpenAlerts,
  fetchRuns,
  queueRun,
} from "./lib/api";
import type { Diff, DriftAlert, RunListEntry } from "./lib/types";
import { CaseSection } from "./components/diff/CaseSection";
import { VerdictHeader } from "./components/diff/VerdictHeader";
import { BandLegend } from "./components/diff/BandLegend";
import { RunsPanel } from "./components/runs/RunsPanel";
import { AlertBanner } from "./components/alerts/AlertBanner";
import "./styles/global.css";
import "./components/diff/diff.css";
import "./components/runs/runs.css";
import "./components/alerts/alerts.css";

const PROMPT_NAME = "stock-summary";
/** Queued runs move on the worker's schedule, not ours, so the list refreshes. */
const POLL_MS = 4000;

export default function App() {
  const [runs, setRuns] = useState<RunListEntry[]>([]);
  const [diff, setDiff] = useState<Diff | null>(null);
  const [baseline, setBaseline] = useState("v1");
  const [candidate, setCandidate] = useState("v2");
  const [error, setError] = useState<string | null>(null);
  const [queueing, setQueueing] = useState<string | null>(null);
  const [alerts, setAlerts] = useState<DriftAlert[]>([]);
  const [acknowledging, setAcknowledging] = useState<number | null>(null);

  const versions = useMemo(
    () => [...new Set(runs.map((entry) => entry.run.prompt_version))].sort(),
    [runs],
  );

  /**
   * The template each version actually ran with, newest run wins.
   *
   * Read from the data rather than kept as a copy here: a second copy would
   * drift from the real one, and "Run v1 again" would quietly queue a run with
   * a template nobody is using any more.
   *
   * 中文：不要在前端自己抄一份，抄了就會漂，按鈕會拿舊的 template 送出去。
   */
  const templates = useMemo(() => {
    const byVersion = new Map<string, string>();
    for (const { run } of runs) {
      byVersion.set(run.prompt_version, run.prompt_template);
    }
    return byVersion;
  }, [runs]);

  const loadRuns = useCallback(async () => {
    try {
      const [nextRuns, openAlerts] = await Promise.all([
        fetchRuns(),
        fetchOpenAlerts(),
      ]);
      setRuns(nextRuns);
      setAlerts(openAlerts);
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    }
  }, []);

  async function handleAcknowledge(id: number) {
    setAcknowledging(id);
    try {
      await acknowledgeAlert(id);
      await loadRuns();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setAcknowledging(null);
    }
  }

  useEffect(() => {
    loadRuns();
    const timer = setInterval(loadRuns, POLL_MS);
    return () => clearInterval(timer);
  }, [loadRuns]);

  useEffect(() => {
    let cancelled = false;
    fetchDiff(PROMPT_NAME, baseline, candidate)
      .then((result) => {
        if (!cancelled) {
          setDiff(result);
          setError(null);
        }
      })
      .catch((cause: Error) => {
        if (!cancelled) {
          setDiff(null);
          setError(cause.message);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [baseline, candidate, runs.length]);

  /**
   * Returns the API's own message on failure rather than a generic one: it
   * explains what to change ("must contain {input}", "give it its own version
   * name"), and rewriting it here would lose that.
   *
   * 中文：直接把 API 的訊息顯示出來——它已經寫清楚該怎麼改了。
   */
  async function handleCreate(version: string, template: string) {
    try {
      await queueRun(PROMPT_NAME, version, template);
      await loadRuns();
      setCandidate(version);
      return null;
    } catch (cause) {
      return cause instanceof Error ? cause.message : String(cause);
    }
  }

  async function handleQueue(version: string) {
    setQueueing(version);
    try {
      const template = templates.get(version);
      if (!template) {
        setError(`No previous run of ${version} to copy a prompt from.`);
        return;
      }
      await queueRun(PROMPT_NAME, version, template);
      await loadRuns();
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : String(cause));
    } finally {
      setQueueing(null);
    }
  }

  return (
    <div className="shell">
      <header className="masthead">
        <h1 className="masthead-title">{PROMPT_NAME}</h1>
        <p className="masthead-sub">
          Three scorers, one verdict. A change smaller than the measured noise is not a change.
        </p>

        <div className="pickers">
          <label>
            Baseline
            <select value={baseline} onChange={(event) => setBaseline(event.target.value)}>
              {versions.map((version) => (
                <option key={version} value={version}>{version}</option>
              ))}
            </select>
          </label>
          <label>
            Candidate
            <select value={candidate} onChange={(event) => setCandidate(event.target.value)}>
              {versions.map((version) => (
                <option key={version} value={version}>{version}</option>
              ))}
            </select>
          </label>
        </div>
      </header>

      <main className="main">
        <AlertBanner
          alerts={alerts}
          onAcknowledge={handleAcknowledge}
          busy={acknowledging}
        />

        {error && (
          <p className="error" role="status">
            {error}
          </p>
        )}

        {diff && (
          <>
            <VerdictHeader diff={diff} />
            <BandLegend />
            {diff.cases.map((comparison) => (
              <CaseSection
                key={comparison.test_case_id}
                comparison={comparison}
                stability={diff.stability?.[comparison.test_case_id]}
                outputs={diff.outputs?.[comparison.test_case_id]}
                baselineVersion={diff.baseline_version}
                candidateVersion={diff.candidate_version}
              />
            ))}
          </>
        )}
      </main>

      <RunsPanel
        runs={runs}
        onQueue={handleQueue}
        queueing={queueing}
        startingTemplate={diff?.candidate_template ?? "{input}"}
        onCreate={handleCreate}
      />
    </div>
  );
}
