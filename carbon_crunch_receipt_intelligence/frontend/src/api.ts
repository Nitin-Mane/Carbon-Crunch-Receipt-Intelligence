import type { JobSnapshot, ProcessingEvent, Receipt, Summary } from "./types";


async function json<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options);
  const payload = await response.json();
  if (!response.ok) throw new Error(payload.detail ?? "The OCR service could not complete this request.");
  return payload as T;
}

export const checkHealth = () => json<{ status: string; ocr_engine: string; deep_ocr_engine: string }>("/api/v1/health");

export const loadSummary = (receiptIds?: string[]) =>
  json<Summary>(`/api/v1/analytics/summary${receiptIds ? `?receipt_ids=${receiptIds.join(",")}` : ""}`);

export const loadReceipts = (receiptIds: string[]) =>
  receiptIds.length ? json<Receipt[]>(`/api/v1/receipts?receipt_ids=${receiptIds.join(",")}`) : Promise.resolve<Receipt[]>([]);

export async function createProcessingJob(files: File[]): Promise<JobSnapshot> {
  const form = new FormData();
  files.forEach((file) => form.append("files", file));
  return json<JobSnapshot>("/api/v1/jobs", { method: "POST", body: form });
}

export const getJob = (jobId: string) => json<JobSnapshot>(`/api/v1/jobs/${jobId}`);

/**
 * Subscribes to a job's live event stream. Returns a cleanup function that
 * closes the connection; safe to call multiple times. Falls back to polling
 * `getJob` if EventSource is unavailable (older browsers, some test
 * environments) so live progress never silently stops working.
 */
export function subscribeToJob(
  jobId: string,
  onEvent: (event: ProcessingEvent) => void,
  onDone: () => void,
  onError: (message: string) => void
): () => void {
  const seen = new Set<number>();
  const handleEvent = (event: ProcessingEvent) => {
    if (seen.has(event.sequence)) return;
    seen.add(event.sequence);
    onEvent(event);
    if (event.stage === "job_completed") onDone();
  };

  if (typeof EventSource === "undefined") {
    let cancelled = false;
    let lastSequence = -1;
    const poll = async () => {
      while (!cancelled) {
        try {
          const snapshot = await getJob(jobId);
          for (const event of snapshot.events) {
            if (event.sequence > lastSequence) {
              lastSequence = event.sequence;
              handleEvent(event);
            }
          }
          if (snapshot.status === "completed") return;
        } catch (reason) {
          onError(reason instanceof Error ? reason.message : "Lost connection to the processing job.");
          return;
        }
        await new Promise((resolve) => setTimeout(resolve, 300));
      }
    };
    poll();
    return () => {
      cancelled = true;
    };
  }

  const source = new EventSource(`/api/v1/jobs/${jobId}/events`);
  source.onmessage = (message) => {
    try {
      const event = JSON.parse(message.data) as ProcessingEvent;
      handleEvent(event);
      if (event.stage === "job_completed") {
        // Close our end as soon as the terminal event is processed, before
        // the server closes its end of the stream (it ends the response
        // right after sending this event). Otherwise the browser's
        // EventSource treats the server-initiated close as a dropped
        // connection and fires onerror even though the job succeeded --
        // only visible with a real EventSource, never in the jsdom-based
        // polling fallback the unit tests exercise.
        source.close();
      }
    } catch {
      // ignore malformed event payloads rather than crashing the workspace
    }
  };
  source.onerror = () => {
    if (source.readyState === EventSource.CLOSED) return;
    onError("Lost connection to the processing job.");
    source.close();
  };
  return () => source.close();
}
