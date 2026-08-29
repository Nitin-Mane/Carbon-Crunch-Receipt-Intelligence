import { useEffect, useState } from "react";

import { checkHealth, loadReceipts, loadSummary } from "./api";
import type { JobSnapshot, Receipt, Summary } from "./types";
import Analytics from "./views/Analytics";
import Overview from "./views/Overview";
import UploadWorkspace from "./views/UploadWorkspace";
import "./styles.css";


type View = "overview" | "process" | "analytics";

/**
 * The browser session intentionally starts empty: no historical receipts or
 * summary are loaded on mount. This is an app for processing what you bring
 * to it right now, not a dashboard over everything ever persisted -- prior
 * runs stay safely in the backend's store and remain available through the
 * API, exports, and a future session, just not preloaded into this one.
 */
export default function App() {
  const [view, setView] = useState<View>("overview");
  const [receipts, setReceipts] = useState<Receipt[]>([]);
  const [summary, setSummary] = useState<Summary | null>(null);
  const [job, setJob] = useState<JobSnapshot | null>(null);
  const [error, setError] = useState("");
  const [connection, setConnection] = useState<"connecting" | "online" | "unavailable">("connecting");

  useEffect(() => {
    checkHealth()
      .then(() => setConnection("online"))
      .catch(() => setConnection("unavailable"));
  }, []);

  const onJobCompleted = async (finishedJob: JobSnapshot) => {
    setJob(finishedJob);
    try {
      const [freshReceipts, freshSummary] = await Promise.all([
        loadReceipts(finishedJob.receipt_ids),
        loadSummary(finishedJob.receipt_ids),
      ]);
      setReceipts((current) => {
        const merged = [...freshReceipts, ...current.filter((record) => !freshReceipts.some((fresh) => fresh.id === record.id))];
        return merged;
      });
      setSummary(freshSummary);
      if (finishedJob.errors.length) {
        setError(`${finishedJob.failed_files} file${finishedJob.failed_files === 1 ? "" : "s"} could not be processed: ${finishedJob.errors[0]}`);
      }
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : "Could not load results for this job.");
    }
  };

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <button className="brand" onClick={() => setView("overview")} aria-label="Carbon Crunch home"><span>CC</span><div><strong>Carbon Crunch</strong><small>Receipt intelligence</small></div></button>
        <nav aria-label="Primary navigation">
          <button className={view === "overview" ? "active" : ""} aria-current={view === "overview" ? "page" : undefined} onClick={() => setView("overview")}><span aria-hidden="true">⌂</span>Overview</button>
          <button className={view === "process" ? "active" : ""} aria-current={view === "process" ? "page" : undefined} onClick={() => setView("process")}><span aria-hidden="true">⇧</span>Process receipts</button>
          <button className={view === "analytics" ? "active" : ""} aria-current={view === "analytics" ? "page" : undefined} onClick={() => setView("analytics")}><span aria-hidden="true">⌁</span>Analytics</button>
        </nav>
        <div className="sidebar-note"><span className={`live-dot ${connection}`} />{connection === "online" ? "Local OCR active" : connection === "connecting" ? "Connecting to OCR" : "OCR unavailable"}<small>This session shows only what you process here.</small></div>
      </aside>
      <main>
        <header className="topbar"><div><span className={`live-dot ${connection}`} />{connection === "online" ? "Operations online" : connection === "connecting" ? "Connecting" : "Operations unavailable"}</div><div className="topbar-actions"><a href="/api/v1/docs">API docs</a><span className="avatar" aria-label="Workspace profile">CC</span></div></header>
        {error && <p className="message error global-error" role="alert">{error}<button aria-label="Dismiss error" onClick={() => setError("")}>×</button></p>}
        <div className="content">
          {view === "overview" && <Overview summary={summary} receipts={receipts} onProcess={() => setView("process")} />}
          {view === "process" && (
            <UploadWorkspace
              receipts={receipts}
              job={job}
              onJobStarted={(started) => { setJob(started); setError(""); }}
              onJobCompleted={onJobCompleted}
              onError={setError}
            />
          )}
          {view === "analytics" && <Analytics summary={summary} />}
        </div>
      </main>
    </div>
  );
}
