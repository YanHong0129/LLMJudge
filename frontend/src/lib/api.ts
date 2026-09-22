import type { Diff, DriftAlert, RunListEntry } from "./types";

const BASE = import.meta.env.VITE_API_URL ?? "http://localhost:8000";

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!response.ok) {
    // The API puts a human-readable reason in `detail`; show that rather than
    // a bare status code, which tells the reader nothing about what to do.
    const body = await response.json().catch(() => null);
    throw new Error(body?.detail ?? `Request failed (${response.status})`);
  }
  return response.json() as Promise<T>;
}

export function fetchRuns(): Promise<RunListEntry[]> {
  return request<RunListEntry[]>("/runs");
}

export function fetchDiff(
  promptName: string,
  baseline: string,
  candidate: string,
): Promise<Diff> {
  const params = new URLSearchParams({
    prompt_name: promptName,
    baseline,
    candidate,
  });
  return request<Diff>(`/runs/diff?${params}`);
}

export function queueRun(
  promptName: string,
  promptVersion: string,
  promptTemplate: string,
): Promise<{ run_id: number; status: string }> {
  return request("/runs", {
    method: "POST",
    body: JSON.stringify({
      prompt_name: promptName,
      prompt_version: promptVersion,
      prompt_template: promptTemplate,
    }),
  });
}

export function fetchOpenAlerts(): Promise<DriftAlert[]> {
  return request<DriftAlert[]>("/alerts?acknowledged=false");
}

export function acknowledgeAlert(id: number): Promise<DriftAlert> {
  return request<DriftAlert>(`/alerts/${id}/acknowledge`, { method: "POST" });
}
