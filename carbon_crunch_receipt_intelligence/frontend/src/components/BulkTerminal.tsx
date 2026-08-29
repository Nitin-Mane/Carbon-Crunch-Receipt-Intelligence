import { useEffect, useRef } from "react";

import type { ProcessingEvent } from "../types";

function timestamp(value: string): string {
  try {
    return new Date(value).toLocaleTimeString();
  } catch {
    return value;
  }
}

/**
 * Professional terminal-style log of real backend bulk-processing events:
 * batch creation, per-file stage transitions, per-file result/error, and
 * the final summary line -- nothing here is a frontend-side simulation.
 */
export default function BulkTerminal({ events, totalFiles }: { events: ProcessingEvent[]; totalFiles: number }) {
  const logRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (logRef.current) logRef.current.scrollTop = logRef.current.scrollHeight;
  }, [events.length]);

  const completedCount = events.filter((event) => event.stage === "file_completed" && event.level !== "error").length;
  const failedCount = events.filter((event) => event.stage === "file_completed" && event.level === "error").length;
  const processed = completedCount + failedCount;
  const percent = totalFiles ? Math.round((processed / totalFiles) * 100) : 0;
  const finished = events.some((event) => event.stage === "job_completed");

  return (
    <div className="bulk-terminal-panel">
      <div className="terminal-summary">
        <span>{processed} / {totalFiles} files processed</span>
        <span className="terminal-ok">{completedCount} succeeded</span>
        {failedCount > 0 && <span className="terminal-fail">{failedCount} failed</span>}
        <div className="progress-track"><span style={{ width: `${percent}%` }} /></div>
      </div>
      <div className="terminal" role="log" aria-live="polite" ref={logRef}>
        {events.map((event) => (
          <div key={event.sequence} className={`terminal-line ${event.level === "error" ? "error" : ""}`}>
            <span className="terminal-time">[{timestamp(event.timestamp)}]</span>
            <span className="terminal-stage">{event.stage}</span>
            {event.source_file && <span className="terminal-file">{event.source_file}</span>}
            <span className="terminal-message">{event.message}</span>
          </div>
        ))}
        {finished && <div className="terminal-line terminal-done">Batch complete.</div>}
      </div>
    </div>
  );
}
