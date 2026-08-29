import { useEffect, useRef, useState } from "react";

import { createProcessingJob, getJob, subscribeToJob } from "../api";
import BulkTerminal from "../components/BulkTerminal";
import ProcessingStageTracker from "../components/ProcessingStageTracker";
import ReceiptTable from "../components/ReceiptTable";
import type { JobSnapshot, ProcessingEvent, Receipt } from "../types";

const allowed = new Set(["image/jpeg", "image/png", "image/webp", "image/tiff", "image/bmp"]);
const imageExtensions = /\.(jpe?g|png|webp|tiff?|bmp)$/i;

function validate(selected: File[]): string | null {
  const unsupported = selected.find((file) => !allowed.has(file.type));
  if (unsupported) return "Use JPEG, PNG, WebP, TIFF, or BMP receipt images.";
  if (selected.some((file) => file.size > 15 * 1024 * 1024)) return "Each receipt image must be 15 MB or smaller.";
  if (selected.length > 50) return "Select no more than 50 receipts in one batch.";
  return null;
}

type Mode = "single" | "bulk";

/** Runs a job to completion, streaming its live events into local state. */
function useJobRun(onJobStarted: (job: JobSnapshot) => void, onJobCompleted: (job: JobSnapshot) => void, onError: (message: string) => void) {
  const [running, setRunning] = useState(false);
  const [events, setEvents] = useState<ProcessingEvent[]>([]);
  const [totalFiles, setTotalFiles] = useState(0);
  const cleanupRef = useRef<() => void>(() => {});

  const run = async (files: File[]) => {
    setRunning(true);
    setEvents([]);
    setTotalFiles(files.length);
    try {
      const job = await createProcessingJob(files);
      onJobStarted(job);
      // Don't seed `events` from the initial job snapshot here -- the
      // subscription below independently replays every event from sequence
      // 0 on its first poll, so seeding twice would duplicate them.
      cleanupRef.current = subscribeToJob(
        job.id,
        (event) => setEvents((current) => [...current, event]),
        async () => {
          setRunning(false);
          try {
            const finished = await getJob(job.id);
            onJobCompleted(finished);
          } catch (reason) {
            onError(reason instanceof Error ? reason.message : "Could not load the finished job.");
          }
        },
        (message) => {
          setRunning(false);
          onError(message);
        }
      );
    } catch (reason) {
      setRunning(false);
      onError(reason instanceof Error ? reason.message : "Could not start processing.");
    }
  };

  useEffect(() => () => cleanupRef.current(), []);

  return { running, events, totalFiles, run };
}

function SingleUpload({ onRun, running, events }: { onRun: (files: File[]) => void; running: boolean; events: ProcessingEvent[] }) {
  const [file, setFile] = useState<File | null>(null);
  const [error, setError] = useState("");
  const input = useRef<HTMLInputElement>(null);

  const choose = (selected: File[]) => {
    const picked = selected[0];
    if (!picked) return;
    const problem = validate([picked]);
    if (problem) {
      setFile(null);
      setError(problem);
      return;
    }
    setError("");
    setFile(picked);
  };

  return (
    <div className="upload-mode-panel">
      <p className="upload-mode-blurb">One receipt in, one confidence-scored JSON record out. Best for checking a single document or testing a tricky scan.</p>
      {!running && (
        <div
          className="drop-zone"
          onDragOver={(event) => event.preventDefault()}
          onDrop={(event) => { event.preventDefault(); choose(Array.from(event.dataTransfer.files)); }}
        >
          <span className="upload-symbol" aria-hidden="true">⇧</span>
          <h2>Drop a single receipt image here</h2>
          <p>JPEG, PNG, WebP, TIFF or BMP · up to 15 MB</p>
          <button className="secondary" onClick={() => input.current?.click()}>Browse for a file</button>
          <input
            ref={input}
            className="sr-only"
            aria-label="Choose a receipt file"
            type="file"
            accept="image/jpeg,image/png,image/webp,image/tiff,image/bmp"
            onChange={(event) => choose(Array.from(event.target.files ?? []))}
          />
        </div>
      )}
      {error && <p className="message error" role="alert">{error}</p>}
      {file && !running && (
        <div className="selection">
          <div><strong>1 receipt ready</strong><span>{file.name} · {(file.size / 1024).toFixed(0)} KB</span></div>
          <button className="primary" onClick={() => onRun([file])}>Process this receipt</button>
        </div>
      )}
      {running && file && <ProcessingStageTracker events={events} sourceFile={file.name} />}
    </div>
  );
}

function BulkFolderUpload({ onRun, running, events, totalFiles }: { onRun: (files: File[]) => void; running: boolean; events: ProcessingEvent[]; totalFiles: number }) {
  const [files, setFiles] = useState<File[]>([]);
  const [folderName, setFolderName] = useState("");
  const [error, setError] = useState("");
  const input = useRef<HTMLInputElement>(null);

  const choose = (selected: File[]) => {
    const images = selected.filter((file) => allowed.has(file.type) || imageExtensions.test(file.name));
    if (!images.length) {
      setFiles([]);
      setFolderName("");
      setError("No supported receipt images were found in that folder.");
      return;
    }
    const problem = validate(images);
    if (problem) {
      setFiles([]);
      setFolderName("");
      setError(problem);
      return;
    }
    const relativePath = (images[0] as File & { webkitRelativePath?: string }).webkitRelativePath;
    setError("");
    setFiles(images);
    setFolderName(relativePath ? relativePath.split("/")[0] : "Selected folder");
  };

  return (
    <div className="upload-mode-panel">
      <p className="upload-mode-blurb">Select a whole folder of receipt images at once — the browser scans it for you, so there's no need to pick files one by one. Every image is processed and reported the same way as a single upload.</p>
      {!running && (
        <div
          className="drop-zone"
          onDragOver={(event) => event.preventDefault()}
          onDrop={(event) => { event.preventDefault(); choose(Array.from(event.dataTransfer.files)); }}
        >
          <span className="upload-symbol" aria-hidden="true">⛶</span>
          <h2>Choose a folder of receipts</h2>
          <p>Non-image files inside the folder are skipped automatically · up to 50 receipts per batch</p>
          <button className="secondary" onClick={() => input.current?.click()}>Browse for a folder</button>
          <input
            ref={input}
            className="sr-only"
            aria-label="Choose a folder of receipt images"
            type="file"
            multiple
            // @ts-expect-error -- webkitdirectory is a real, widely-supported browser attribute not yet in the DOM lib types
            webkitdirectory=""
            directory=""
            onChange={(event) => choose(Array.from(event.target.files ?? []))}
          />
        </div>
      )}
      {error && <p className="message error" role="alert">{error}</p>}
      {!!files.length && !running && (
        <div className="selection">
          <div><strong>{files.length} receipt{files.length === 1 ? "" : "s"} found in "{folderName}"</strong><span>{files.map((file) => file.name).join(" · ")}</span></div>
          <button className="primary" onClick={() => onRun(files)}>Process {files.length} receipt{files.length === 1 ? "" : "s"}</button>
        </div>
      )}
      {running && <BulkTerminal events={events} totalFiles={totalFiles} />}
    </div>
  );
}

export default function UploadWorkspace({
  receipts,
  onJobStarted,
  onJobCompleted,
  onError,
}: {
  receipts: Receipt[];
  job: JobSnapshot | null;
  onJobStarted: (job: JobSnapshot) => void;
  onJobCompleted: (job: JobSnapshot) => void;
  onError: (message: string) => void;
}) {
  const [mode, setMode] = useState<Mode>("single");
  const { running, events, totalFiles, run } = useJobRun(onJobStarted, onJobCompleted, onError);

  return (
    <div className="view-stack">
      <header className="page-heading"><span className="eyebrow">OCR workspace</span><h1>Process receipts</h1><p>Two distinct paths: a single receipt for quick checks, or a whole folder for bulk processing. Both run the same pipeline — image analysis, OCR, then key-field extraction — and every result keeps its confidence and source text. Nothing is sent until you click Process.</p></header>
      <section className="panel upload-panel">
        <div className="mode-tabs" role="tablist" aria-label="Upload mode">
          <button role="tab" aria-selected={mode === "single"} className={mode === "single" ? "active" : ""} disabled={running} onClick={() => setMode("single")}>
            <span aria-hidden="true">▢</span> Single receipt
          </button>
          <button role="tab" aria-selected={mode === "bulk"} className={mode === "bulk" ? "active" : ""} disabled={running} onClick={() => setMode("bulk")}>
            <span aria-hidden="true">⛶</span> Bulk folder upload
          </button>
        </div>
        {mode === "single"
          ? <SingleUpload onRun={run} running={running && mode === "single"} events={events} />
          : <BulkFolderUpload onRun={run} running={running && mode === "bulk"} events={events} totalFiles={totalFiles} />}
      </section>
      <section className="panel pipeline-panel">
        <div className="panel-heading"><div><span className="eyebrow">How every receipt is read</span><h2>Processing pipeline</h2></div></div>
        <ol className="pipeline-steps">
          <li><strong>1. Image analysis</strong><span>Quality assessment, then adaptive OpenCV restoration (denoise, deskew, CLAHE contrast)</span></li>
          <li><strong>2. OCR</strong><span>Tesseract first pass; low-confidence receipts get a second, fine-tuned deep-OCR pass automatically</span></li>
          <li><strong>3. Field extraction &amp; validation</strong><span>Vendor, date, total, and line items, each with its own confidence and consistency checks</span></li>
          <li><strong>4. Currency &amp; storage</strong><span>Confidence-gated USD conversion, then the structured JSON record is saved</span></li>
        </ol>
      </section>
      <section className="panel"><div className="panel-heading"><div><span className="eyebrow">Structured outcome</span><h2>Extraction results</h2></div><div className="export-links"><a href="/api/v1/exports/json">JSON</a><a href="/api/v1/exports/csv">CSV</a><a href="/api/v1/exports/xlsx">Excel</a></div></div><ReceiptTable receipts={receipts} /></section>
    </div>
  );
}
