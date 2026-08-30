# Carbon Crunch Receipt Intelligence

A local-first, confidence-aware receipt intelligence application. It converts noisy receipt images into structured JSON without inventing missing values, keeps every uncertain field visible with a review status, aggregates financial data with confidence-gated USD conversion, and reports a transparent, modeled estimate of digital-workflow carbon impact.

## Screenshots

All screenshots below are from a live run of this application (real backend, real OCR, no mocked data).

#### Upload a single receipt

![Single receipt upload, ready to process](docs/screenshots/01-upload-ready.png)

#### Live, backend-driven processing

Progress is real: each step lights up only when its Server-Sent Event arrives from the backend, not a frontend timer.

![Live stage-by-stage processing animation](docs/screenshots/02-live-processing.png)

#### Extraction results

Every result keeps its OCR engine, confidence score, and review status alongside vendor, date, and total.

![Populated extraction results table](docs/screenshots/03-results-table.png)

#### Receipt detail — image left, extracted text right

![Receipt detail modal with image and OCR text side by side](docs/screenshots/04-receipt-detail.png)

#### Bulk folder upload with a live terminal log

![Bulk upload terminal log streaming real backend events](docs/screenshots/05-bulk-terminal.png)

#### Operational dashboard

![Overview dashboard with metrics and sustainability estimate](docs/screenshots/06-overview.png)

#### Analytics — financial, reliability, and carbon detail

![Analytics dashboard with vendor spend and confidence health](docs/screenshots/07-analytics.png)

## Processing pipeline

```text
Image
  -> quality assessment
  -> adaptive OpenCV preprocessing (orientation, perspective, denoise, deskew, CLAHE)
  -> Tesseract OCR (word-level tokens + confidence)
  -> fine-tuned VietOCR re-read for low-confidence receipts (selective, not blanket)
  -> layout-aware field extraction (vendor, date, total, items)
  -> receipt-specific CRF field labeling (STORE / DATE / ITEM / ITEM_PRICE / TOTAL / O)
  -> validation (duplicate items, item-sum vs. total)
  -> confidence-gated Frankfurter currency conversion to USD
  -> structured JSON, persisted per receipt
```

No VLM/LLM is used anywhere in this production path. `notebooks/08_VLM_Receipt_Extraction_SmolVLM.ipynb` and `notebooks/09_ByT5_Confidence_Routed_Correction.ipynb` are research-only explorations of alternative approaches and are not application dependencies.

## What is delivered

- A FastAPI backend: OpenCV preprocessing (ported from notebook 03's verified pipeline), Tesseract + selective fine-tuned VietOCR recognition, rule-based field extraction with a token-geometry row-reconstruction fix (see below), a `sklearn-crfsuite` field labeler trained on weak labels, validation, and confidence-gated Frankfurter USD conversion.
- A React operations interface: session-scoped (no historical data preloaded), single-file and whole-folder bulk upload, live backend-driven processing animation (no frontend timers), a professional terminal log for bulk jobs, a per-receipt detail modal (image left, extracted text/fields right), and business-language dashboards.
- Real-time progress via Server-Sent Events, backed by an in-process job registry.
- JSON, CSV, and Excel exports, scoped to the current session's receipts.
- Local JSON persistence by default and optional MongoDB persistence behind the same repository contract.

## Start the application

See the repository root `README.md` for full setup (Conda environment, dependencies, dataset) and run instructions (`python main.py` for the backend, `npm run dev` for the frontend).

### Training the CRF field labeler

The repository ships a trained artifact at `backend/app/models/receipt_fields_crf.joblib`. To retrain it after re-running the notebook pipeline:

```powershell
conda activate project
cd backend
python scripts\train_crf.py --project-root ..\.. --output app\models\receipt_fields_crf.joblib
```

**Weak-label scope**: no independently labeled per-token ground truth exists for this dataset. The CRF is trained on labels derived from the notebook pipeline's own high-precision (`requires_review is False`) extraction evidence, mapped onto Tesseract word tokens by bounding-box overlap. Reported train/validation/test figures are *weak-label agreement*, not verified accuracy. If the artifact is missing, the backend degrades gracefully (`/api/v1/health` reports `"crf_field_labeling": "degraded"`) rather than failing.

## Notebook pipeline

`notebooks/01` through `notebooks/07` form the research pipeline the backend's image processing, OCR, and CRF training reuse (notebook findings are ported into focused backend modules, not imported at runtime). `08` (SmolVLM) and `09` (ByT5) are excluded from the production path by design — see their own notebooks for what was tested and why it wasn't adopted.

## API surface

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/api/v1/health` | Runtime readiness, including CRF/deep-OCR availability |
| POST | `/api/v1/receipts/extract` | Process one image synchronously |
| POST | `/api/v1/receipts/extract-bulk` | Process up to 50 images synchronously, partial-failure safe |
| POST | `/api/v1/jobs` | Submit one or many images as a background job with live progress |
| GET | `/api/v1/jobs/{id}` | Poll a job's current snapshot |
| GET | `/api/v1/jobs/{id}/events` | Server-Sent Events stream of real processing stages |
| GET | `/api/v1/receipts?receipt_ids=...` | Return stored receipts, optionally filtered to a set of IDs |
| GET | `/api/v1/receipts/{id}/image/{original\|processed}` | Fetch a receipt's stored image |
| GET | `/api/v1/analytics/summary?receipt_ids=...` | Financial, reliability, throughput, and sustainability metrics |
| GET | `/api/v1/exports/{json\|csv\|xlsx}?receipt_ids=...` | Download results, optionally scoped to a session |

The synchronous `extract`/`extract-bulk` endpoints and their response shape are unchanged from the original MVP; the job/SSE endpoints are additive and are what the React app's live-progress workspace uses.

## Session-scoped frontend

The browser session intentionally starts empty: no historical receipts or summary are fetched on load, only a health check. This is a frontend/session presentation rule, not data deletion — everything already processed remains in the backend's store, reachable through `/api/v1/receipts`, exports, and a future session. After a job completes, the app loads only that job's receipts and a summary scoped to them.

## Confidence and review handling

Every core field carries `value`, `confidence`, `low_confidence`, and a `status` of `ACCEPTED`, `REVIEW`, or `LOW_CONFIDENCE`. Missing information stays `null` and is flagged rather than invented. `backend/app/services/confidence.py` defines the intended OCR + CRF + parser + layout + consistency composition; the live extraction path currently populates confidence from OCR evidence directly (the `ConfidenceService`/CRF-driven per-field breakdown is implemented and tested in isolation but not yet the primary field detector — a known next integration step, not a silent gap).

**Known limitation**: item extraction (name + price) is reliable when both appear on the same printed row, and unreliable when a receipt's layout splits an item across two physical rows (name on one line, quantity/price on the next) — this affects a meaningful minority of receipts in this dataset and is a genuine open problem, not a regression.

Detected amounts are grouped by currency and never combined across currencies as a single financial figure. USD conversion only counts `ACCEPTED`-confidence totals with a successful Frankfurter conversion; low-confidence totals and unsupported currencies are reported separately as review-pending/excluded, never silently included or excluded from context.

The dataset has no independently labeled ground truth. Notebook 06 spot-checks 15 manually transcribed receipts against the pipeline's own output for one accuracy number that is not measured against the pipeline's own OCR engines; every other OCR/CER figure in this project is explicitly scoped as a proxy against Tesseract's own pseudo-labels, not verified accuracy.

## Sustainability estimate

The dashboard reports a **modeled estimate**, not measured avoided emissions:

```text
processing emissions = processing hours × device kW × grid kg CO2e/kWh
net avoided estimate = paper receipt baseline − processing emissions
```

Defaults: `0.0025 kg CO2e` per paper receipt, `65 W` device power, `0.475 kg CO2e/kWh` grid intensity — all configurable via environment variables and visible in the analytics response.

## Tests

```powershell
conda activate project
cd backend; pytest -q
cd ..\frontend; npm test -- --run; npm run build
```

Backend: 50 tests covering image preprocessing/orientation regressions, OCR, reading order, CRF features and artifact round-trip, extraction, confidence/validation/parsing, currency conversion (live Frankfurter contract + cache), jobs/SSE event ordering and partial-failure handling, persistence, and export schemas. Frontend: session-empty startup, upload validation, proceed-gated processing, live stage/terminal rendering from real backend events, the receipt detail modal, and the financial summary.

The extraction output needs human review for low-confidence fields before accounting use. This is a confidence-aware business workflow, not an unattended bookkeeping system.
