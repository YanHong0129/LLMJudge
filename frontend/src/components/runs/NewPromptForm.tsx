import { useState } from "react";

interface Props {
  /** Starting text, so a new version is edited from an existing one. */
  startingTemplate: string;
  /** Returns an error message to show, or null when the run was queued. */
  onSubmit: (version: string, template: string) => Promise<string | null>;
}

/**
 * Write a prompt and queue a run of it.
 *
 * Collapsed by default: most visits are to read a verdict, not to write a
 * prompt, and an open textarea would compete with the thing being read.
 *
 * 中文：預設收起來——大部分時候是來看判定的，不是來寫 prompt 的。
 */
export function NewPromptForm({ startingTemplate, onSubmit }: Props) {
  const [version, setVersion] = useState("");
  const [template, setTemplate] = useState(startingTemplate);
  const [problem, setProblem] = useState<string | null>(null);
  const [submitting, setSubmitting] = useState(false);

  async function handleSubmit(event: React.FormEvent) {
    event.preventDefault();
    setSubmitting(true);
    setProblem(null);
    const message = await onSubmit(version.trim(), template);
    setProblem(message);
    if (message === null) setVersion("");
    setSubmitting(false);
  }

  return (
    <details className="new-prompt">
      <summary className="new-prompt-summary">Write a new prompt</summary>

      <form onSubmit={handleSubmit}>
        <label className="field">
          <span className="field-label">Version name</span>
          <input
            className="field-input"
            value={version}
            onChange={(event) => setVersion(event.target.value)}
            placeholder="terse"
            required
          />
          <span className="field-help">
            Its own name, not one already in use. Runs of the same name are
            averaged together, so reusing one would mix two prompts.
          </span>
        </label>

        <label className="field">
          <span className="field-label">Prompt</span>
          <textarea
            className="field-input field-textarea"
            value={template}
            onChange={(event) => setTemplate(event.target.value)}
            rows={4}
            required
          />
          <span className="field-help">
            <code>{"{input}"}</code> is where each test case's text is inserted.
          </span>
        </label>

        {problem && (
          <p className="field-problem" role="alert">
            {problem}
          </p>
        )}

        <button type="submit" className="run-button" disabled={submitting}>
          {submitting ? "Queueing…" : "Queue run"}
        </button>
      </form>
    </details>
  );
}
