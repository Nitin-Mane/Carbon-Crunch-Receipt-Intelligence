import type { ProcessingEvent } from "../types";

const STAGE_LABELS: Record<string, string> = {
  job_created: "Job created",
  file_validated: "Validating file",
  image_preprocessed: "Analyzing image quality & preprocessing",
  ocr_completed: "Running OCR",
  fields_extracted: "Extracting structured fields",
  receipt_validated: "Validating extracted fields",
  currency_converted: "Converting to USD",
  json_persisted: "Saving structured JSON",
  file_completed: "Finished",
  job_completed: "Job completed",
};

const STAGE_ORDER = [
  "job_created", "file_validated", "image_preprocessed", "ocr_completed",
  "fields_extracted", "receipt_validated", "currency_converted", "json_persisted", "file_completed",
];

function label(stage: string): string {
  return STAGE_LABELS[stage] ?? stage;
}

/**
 * Renders the live stage-by-stage animation for single-image processing,
 * driven entirely by real backend SSE events -- no timer-based simulation.
 */
export default function ProcessingStageTracker({ events, sourceFile }: { events: ProcessingEvent[]; sourceFile: string }) {
  const relevant = events.filter((event) => !event.source_file || event.source_file === sourceFile);
  const reached = new Set(relevant.map((event) => event.stage));
  const latest = relevant[relevant.length - 1];
  const failed = relevant.some((event) => event.level === "error");
  const done = reached.has("file_completed") || reached.has("job_completed");

  return (
    <div className="stage-tracker" role="status" aria-live="polite">
      <ol>
        {STAGE_ORDER.map((stage) => {
          const isReached = reached.has(stage);
          const isCurrent = latest?.stage === stage && !done;
          return (
            <li key={stage} className={isReached ? (isCurrent ? "current" : "done") : "pending"}>
              <span className="stage-marker" aria-hidden="true">{isReached && !isCurrent ? "✓" : isCurrent ? "…" : ""}</span>
              {label(stage)}
            </li>
          );
        })}
      </ol>
      {latest && (
        <p className={`stage-message ${failed ? "error" : ""}`}>{latest.message}</p>
      )}
    </div>
  );
}
