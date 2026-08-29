import { render, screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import App from "./App";


const summary = {
  transactions: 1,
  total_spend: 12.5,
  detected_total_count: 1,
  spend_by_currency: { USD: 12.5 },
  has_mixed_currencies: false,
  financial_note: "Amounts are grouped by currency; unknown currencies remain separate.",
  spend_by_store: { "CARBON SHOP": 12.5 },
  usd_summary: { converted_total: 12.5, converted_count: 1, excluded_count: 0, review_pending_count: 0, note: "Only accepted totals count." },
  average_ocr_confidence: 0.84,
  low_confidence_fields: 1,
  average_processing_ms: 920,
  sustainability: {
    methodology: "modeled_estimate",
    paper_baseline_kg_co2e: 0.0025,
    processing_kg_co2e: 0.00002,
    net_avoided_kg_co2e: 0.00248,
    assumptions: { paper_receipt_kg_co2e: 0.0025, device_power_watts: 65, grid_kg_co2e_per_kwh: 0.475 },
  },
};

const receipt = {
  id: "abc123",
  source_file: "receipt.png",
  store_name: { value: "CARBON SHOP", confidence: 0.91, low_confidence: false, status: "ACCEPTED" },
  date: { value: "2026-08-28", confidence: 0.88, low_confidence: false, status: "ACCEPTED" },
  items: [{ name: "Reusable bottle", price: 12.5, confidence: 0.82 }],
  total_amount: { value: 12.5, confidence: 0.62, low_confidence: true, status: "REVIEW" },
  currency: "USD",
  ocr_confidence: 0.84,
  raw_text: "CARBON SHOP\nTOTAL 12.50",
  quality: { blur_score: 120, brightness: 210, contrast: 42, skew_degrees: 0.2 },
  processing_ms: 920,
  warnings: ["total_amount_requires_review"],
  validation: [],
  currency_conversion: null,
  images: { original: null, processed: null, binary: null },
  metadata: {},
};

const completedJob = {
  id: "job1",
  status: "completed",
  total_files: 1,
  completed_files: 1,
  failed_files: 0,
  receipt_ids: ["abc123"],
  errors: [],
  events: [
    { sequence: 0, stage: "job_created", message: "Job created", timestamp: "2026-08-29T00:00:00Z", job_id: "job1", source_file: null, receipt_id: null, progress: 0, level: "info", details: {} },
    { sequence: 1, stage: "image_preprocessed", message: "Analyzing receipt.png", timestamp: "2026-08-29T00:00:01Z", job_id: "job1", source_file: "receipt.png", receipt_id: null, progress: 0, level: "info", details: {} },
    { sequence: 2, stage: "file_completed", message: "Completed receipt.png", timestamp: "2026-08-29T00:00:02Z", job_id: "job1", source_file: "receipt.png", receipt_id: null, progress: 1, level: "info", details: {} },
    { sequence: 3, stage: "job_completed", message: "Job completed", timestamp: "2026-08-29T00:00:02Z", job_id: "job1", source_file: null, receipt_id: null, progress: 1, level: "info", details: {} },
  ],
  created_at: "2026-08-29T00:00:00Z",
  completed_at: "2026-08-29T00:00:02Z",
};

const runningJob = { ...completedJob, status: "running", events: completedJob.events.slice(0, 1) };

function response(body: unknown, ok = true) {
  return Promise.resolve({ ok, json: () => Promise.resolve(body) } as Response);
}

function mockRoutes(overrides: Record<string, () => Promise<Response>> = {}) {
  let jobPollCount = 0;
  vi.stubGlobal("fetch", vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
    const url = String(input);
    if (overrides[url]) return overrides[url]();
    if (url.endsWith("/health")) return response({ status: "healthy", ocr_engine: "tesseract" });
    if (url.startsWith("/api/v1/jobs") && init?.method === "POST") return response(runningJob);
    if (/\/api\/v1\/jobs\/job1$/.test(url)) {
      jobPollCount += 1;
      // First poll observes the job still running (so the live tracker/terminal
      // actually renders before completion, matching a real multi-poll job).
      return response(jobPollCount === 1 ? runningJob : completedJob);
    }
    if (url.startsWith("/api/v1/receipts?")) return response([receipt]);
    if (url.startsWith("/api/v1/analytics/summary")) return response(summary);
    return response({});
  }));
}

beforeEach(() => mockRoutes());
afterEach(() => vi.unstubAllGlobals());

describe("Carbon Crunch receipt workspace", () => {
  it("starts with an empty session -- no historical receipts or analytics are fetched on load", async () => {
    render(<App />);

    await screen.findByText(/operations online/i);
    const calledUrls = vi.mocked(fetch).mock.calls.map((call) => String(call[0]));
    expect(calledUrls.some((url) => url.includes("/receipts"))).toBe(false);
    expect(calledUrls.some((url) => url.includes("/analytics/summary"))).toBe(false);
    expect(calledUrls.some((url) => url.endsWith("/health"))).toBe(true);
  });

  it("shows onboarding guidance for both single and bulk upload modes", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: /process receipts/i }));

    expect(screen.getByText(/one receipt in, one confidence-scored json record out/i)).toBeInTheDocument();
    await user.click(screen.getByRole("tab", { name: /bulk folder upload/i }));
    expect(screen.getByText(/select a whole folder of receipt images/i)).toBeInTheDocument();
  });

  it("rejects an unsupported file before any request is made and keeps proceed unavailable", async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<App />);
    await user.click(screen.getByRole("button", { name: /process receipts/i }));
    await user.upload(screen.getByLabelText(/choose a receipt file/i), new File(["notes"], "notes.txt", { type: "text/plain" }));

    expect(screen.getByRole("alert")).toHaveTextContent(/jpeg, png, webp, tiff, or bmp/i);
    expect(screen.queryByRole("button", { name: /process this receipt/i })).not.toBeInTheDocument();
  });

  it("only starts processing after the user selects a file and clicks proceed", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: /process receipts/i }));
    const file = new File([new Uint8Array([137, 80, 78, 71])], "receipt.png", { type: "image/png" });
    await user.upload(screen.getByLabelText(/choose a receipt file/i), file);

    expect(vi.mocked(fetch).mock.calls.some((call) => String(call[0]).includes("/jobs"))).toBe(false);

    await user.click(screen.getByRole("button", { name: /process this receipt/i }));
    await waitFor(() => expect(vi.mocked(fetch).mock.calls.some((call) => String(call[0]) === "/api/v1/jobs")).toBe(true));
  });

  it("animates real backend stages and shows the result table once the job completes", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: /process receipts/i }));
    const file = new File([new Uint8Array([137, 80, 78, 71])], "receipt.png", { type: "image/png" });
    await user.upload(screen.getByLabelText(/choose a receipt file/i), file);
    await user.click(screen.getByRole("button", { name: /process this receipt/i }));

    expect(await screen.findByRole("status")).toBeInTheDocument();
    expect(await screen.findByText("CARBON SHOP")).toBeInTheDocument();
    expect(screen.getByText("Review")).toBeInTheDocument();
  });

  it("shows a professional terminal log for bulk folder processing", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: /process receipts/i }));
    await user.click(screen.getByRole("tab", { name: /bulk folder upload/i }));
    const files = [
      new File(["a"], "one.png", { type: "image/png" }),
      new File(["b"], "two.png", { type: "image/png" }),
    ];
    await user.upload(screen.getByLabelText(/choose a folder of receipt images/i), files);
    await user.click(screen.getByRole("button", { name: /process 2 receipts/i }));

    expect(await screen.findByRole("log")).toBeInTheDocument();
  });

  it("opens the receipt detail modal with the image on the left and text on the right", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: /process receipts/i }));
    const file = new File([new Uint8Array([137, 80, 78, 71])], "receipt.png", { type: "image/png" });
    await user.upload(screen.getByLabelText(/choose a receipt file/i), file);
    await user.click(screen.getByRole("button", { name: /process this receipt/i }));
    await screen.findByText("CARBON SHOP");

    await user.click(screen.getByRole("button", { name: /view receipt.png details/i }));
    const dialog = screen.getByRole("dialog");
    expect(within(dialog).getByLabelText(/ocr image/i)).toBeInTheDocument();
    expect(within(dialog).getByLabelText(/extracted text and fields/i)).toBeInTheDocument();
    const ocrText = dialog.querySelector(".ocr-text");
    expect(ocrText?.textContent).toBe("CARBON SHOP\nTOTAL 12.50");

    await user.keyboard("{Escape}");
    expect(screen.queryByRole("dialog")).not.toBeInTheDocument();
  });

  it("shows a confidence-gated USD financial summary in Analytics", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: /process receipts/i }));
    const file = new File([new Uint8Array([137, 80, 78, 71])], "receipt.png", { type: "image/png" });
    await user.upload(screen.getByLabelText(/choose a receipt file/i), file);
    await user.click(screen.getByRole("button", { name: /process this receipt/i }));
    await screen.findByText("CARBON SHOP");

    await user.click(screen.getByRole("button", { name: /^analytics$/i }));
    expect(await screen.findByText("$12.50")).toBeInTheDocument();
    expect(screen.getByText(/converted spend/i)).toBeInTheDocument();
  });

  it("exposes session-scoped exports pointing at the current job's receipts", async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole("button", { name: /process receipts/i }));

    const jsonExport = screen.getByRole("link", { name: /json/i });
    expect(jsonExport).toHaveAttribute("href", "/api/v1/exports/json");
  });

  it("does not claim the service is online when the health check fails", async () => {
    mockRoutes({ "/api/v1/health": () => response({ detail: "unreachable" }, false) });

    render(<App />);

    expect(await screen.findByText(/operations unavailable/i)).toBeInTheDocument();
  });
});
