export type ExtractionStatus = "ACCEPTED" | "REVIEW" | "LOW_CONFIDENCE";

export type Evidence = {
  kind: string;
  source: string;
  text: string | null;
  confidence: number;
  bbox: [number, number, number, number] | null;
  metadata: Record<string, unknown>;
};

export type ConfidenceBreakdown = {
  ocr: number;
  crf: number;
  parser: number;
  layout: number;
  consistency: number;
};

export type ConfidenceField = {
  value: string | number | null;
  confidence: number;
  low_confidence: boolean;
  status?: ExtractionStatus | null;
  confidence_breakdown?: ConfidenceBreakdown;
  evidence?: Evidence[];
};

export type ValidationCheck = {
  code: string;
  passed: boolean;
  message: string;
  severity: string;
  details: Record<string, unknown>;
};

export type CurrencyConversion = {
  original_amount: string | number | null;
  original_currency: string | null;
  usd_amount: string | number | null;
  rate: string | number | null;
  rate_date: string | null;
  rate_source: string | null;
  converted: boolean;
  used_cached_rates: boolean;
  error: string | null;
};

export type ImageAssets = {
  original: string | null;
  processed: string | null;
  binary: string | null;
};

export type Receipt = {
  id: string;
  source_file: string;
  store_name: ConfidenceField;
  date: ConfidenceField;
  items: { name: string; price: number; confidence: number }[];
  total_amount: ConfidenceField;
  currency: string | null;
  ocr_confidence: number;
  raw_text: string;
  quality: { blur_score: number; brightness: number; contrast: number; skew_degrees: number };
  processing_ms: number;
  warnings: string[];
  validation?: ValidationCheck[];
  currency_conversion?: CurrencyConversion | null;
  images?: ImageAssets;
  metadata: Record<string, unknown>;
};

export type Sustainability = {
  methodology: "modeled_estimate";
  paper_baseline_kg_co2e: number;
  processing_kg_co2e: number;
  net_avoided_kg_co2e: number;
  assumptions: {
    paper_receipt_kg_co2e: number;
    device_power_watts: number;
    grid_kg_co2e_per_kwh: number;
  };
};

export type UsdSummary = {
  converted_total: number;
  converted_count: number;
  excluded_count: number;
  review_pending_count: number;
  note: string;
};

export type Summary = {
  transactions: number;
  total_spend: number;
  detected_total_count: number;
  spend_by_currency: Record<string, number>;
  has_mixed_currencies: boolean;
  financial_note: string;
  spend_by_store: Record<string, number>;
  usd_summary: UsdSummary;
  average_ocr_confidence: number;
  low_confidence_fields: number;
  average_processing_ms: number;
  sustainability: Sustainability;
};

export type BulkResult = {
  succeeded: number;
  failed: number;
  results: Receipt[];
  errors: { source_file: string; error: string }[];
};

export type ProcessingEvent = {
  sequence: number;
  stage: string;
  message: string;
  timestamp: string;
  job_id: string | null;
  source_file: string | null;
  receipt_id: string | null;
  progress: number;
  level: string;
  details: Record<string, unknown>;
};

export type JobSnapshot = {
  id: string;
  status: "running" | "completed";
  total_files: number;
  completed_files: number;
  failed_files: number;
  receipt_ids: string[];
  errors: string[];
  events: ProcessingEvent[];
  created_at: string;
  completed_at: string | null;
};
