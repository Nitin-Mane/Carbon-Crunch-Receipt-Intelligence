# Carbon Crunch Receipt Intelligence

Confidence-aware receipt OCR, key information extraction, and financial summarization — built as an auditable notebook research pipeline and operationalized as a FastAPI + React application.

Noisy receipt images (blur, skew, rotation, uneven lighting) are converted into structured, per-field-confidence-scored JSON without inventing missing values. Uncertain fields stay visible and flagged for review rather than silently guessed.

## Table of contents

- [Architecture and pipeline](#architecture-and-pipeline)
- [Repository structure](#repository-structure)
- [Dataset](#dataset)
- [Setup](#setup)
- [Running the notebooks](#running-the-notebooks)
- [Running the application](#running-the-application)
- [Model artifacts](#model-artifacts)
- [API surface](#api-surface)
- [Testing](#testing)
- [Confidence and review handling](#confidence-and-review-handling)

## Architecture and pipeline

One processing pipeline, exercised two ways: as seven sequential, auditable notebooks for research and validation, and as a single FastAPI use case for the live application. Both share the same image-processing and extraction logic — the application ports the notebooks' verified functions into backend modules rather than reimplementing them.

### Processing pipeline

```mermaid
flowchart TD
    A[Receipt image] --> B[Quality assessment<br/>blur, brightness, contrast]
    B --> C[Adaptive OpenCV preprocessing<br/>perspective correction, orientation,<br/>denoise, deskew, CLAHE contrast]
    C --> D[Tesseract OCR<br/>word-level tokens + confidence]
    D -->|confidence below threshold| E[Fine-tuned VietOCR re-read<br/>selective, not blanket]
    D -->|confidence sufficient| F[Row-reconstructed field extraction<br/>vendor, date, total, items]
    E --> F
    F --> G[CRF field labeling<br/>STORE / DATE / ITEM / ITEM_PRICE / TOTAL / O]
    G --> H[Validation<br/>duplicate items, item-sum vs. total]
    H --> I[Confidence-gated currency conversion<br/>live Frankfurter FX rates to USD]
    I --> J[Structured JSON per receipt]
```

### System architecture

```mermaid
flowchart LR
    subgraph Research["Research pipeline — notebooks/"]
        direction TB
        N1["01 EDA"] --> N2["02 Split & triage"] --> N3["03 Image preprocessing"]
        N3 --> N4["04 VietOCR fine-tuning"] --> N5["05 OCR"]
        N5 --> N6["06 Key information extraction"] --> N7["07 Financial summary"]
    end

    subgraph Application["carbon_crunch_receipt_intelligence/"]
        direction TB
        BE["FastAPI backend<br/>image processing · OCR · CRF labeling<br/>validation · currency conversion<br/>job registry + SSE"]
        FE["React frontend<br/>upload workspace · live progress<br/>receipt detail modal · dashboards"]
        BE <--> |REST + Server-Sent Events| FE
    end

    Research -.->|verified functions ported into| BE
```

### Component responsibilities

| Component | Responsibility |
|---|---|
| `backend/app/services/image_processing.py` | Perspective correction, evidence-based orientation (text geometry + OCR + shape + Tesseract OSD), conditional denoise/deblur, CLAHE contrast |
| `backend/app/services/ocr.py`, `deep_ocr.py` | Tesseract word-level OCR; selective fine-tuned VietOCR re-read when Tesseract confidence is low |
| `backend/app/services/reading_order.py`, `text_detection.py` | Deterministic reading-order reconstruction from bounding boxes |
| `backend/app/services/extraction.py` | Vendor/date/total/item extraction with token-geometry row reconstruction (see below) |
| `backend/app/services/sequence_labeling.py` | `sklearn-crfsuite` field labeler (`STORE`, `DATE`, `ITEM`, `ITEM_PRICE`, `TOTAL`, `O`), trained on weak labels |
| `backend/app/services/confidence.py`, `validation.py` | Per-field confidence composition and consistency checks (duplicate items, item-sum vs. total) |
| `backend/app/services/currency.py` | Live Frankfurter FX rates, `Decimal`-precision conversion, confidence-gated |
| `backend/app/services/jobs.py` | In-process job registry powering the frontend's live-progress Server-Sent Events |
| `frontend/src/` | Session-scoped React UI: single/bulk upload, live processing animation, receipt detail modal, dashboards |

A receipt's OCR line detection is geometry-based (illumination-normalized, adaptive-threshold, morphologically-joined text boxes), which is tuned for recognition quality and can split a label and its amount (e.g. `Total` / `21.00`) across two detections when a wide gap separates them on the printed row. `extraction.py` reconstructs logical rows from token geometry before matching keyword-plus-amount patterns, specifically to correct this.

## Repository structure

```text
notebooks/                                  Research pipeline, run in order 01 -> 07
  01_Exploratory_Data_Analysis.ipynb
  02_Data_Preparation_and_Splitting.ipynb
  03_Image_Preprocessing_and_Augmentation.ipynb
  04_VietOCR_Training_and_Finetuning.ipynb
  05_Text_Detection_and_Recognition.ipynb
  06_Key_Information_Extraction.ipynb
  07_Receipt_Analytics_and_USD_Summary.ipynb
  08_VLM_Receipt_Extraction_SmolVLM.ipynb      Research-only: alternative-approach comparison
  09_ByT5_Confidence_Routed_Correction.ipynb   Research-only: alternative-approach comparison
  tests/test_image_preprocessing_research.py   Regression tests for notebook 03

data/
  ground_truth_sample.json                    15 manually transcribed receipts, used for an
                                               independent accuracy spot-check in notebook 06

carbon_crunch_receipt_intelligence/
  backend/
    main.py                                   Run with: python main.py
    requirements.txt                          Narrower subset, API-only
    app/                                       FastAPI application source
    scripts/train_crf.py                       CRF training script
    tests/                                     pytest suite
  frontend/                                    React + TypeScript application
  README.md                                    Application-specific reference (API, confidence policy)

requirements.txt                              Full dependency set: notebooks + backend
```

## Dataset

The 371-image receipt dataset (SROIE-style scans and phone photographs) is not included in this repository.

**Dataset link:** https://drive.google.com/drive/folders/1RNoCZIMTXn1LqHAKBWJdOz_jhsSmdKF?usp=drive_link

Download it and place the images at `data/AI-OCR dataset/` relative to the repository root before running the notebooks:

```text
data/
  AI-OCR dataset/
    <371 receipt images>
  ground_truth_sample.json
```

## Setup

Prerequisites: [Conda](https://docs.conda.io/), [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) available on `PATH`, and [Node.js](https://nodejs.org/) 20+.

### 1. Create and activate the Conda environment

```powershell
conda create -n project python=3.10
conda activate project
```

### 2. Install Python dependencies

Installing from the repository root covers both the research notebooks and the FastAPI backend:

```powershell
pip install -r requirements.txt
```

(If you only want to run the API without the notebooks, `carbon_crunch_receipt_intelligence\backend\requirements.txt` is a narrower subset.)

### 3. Install frontend dependencies

```powershell
cd carbon_crunch_receipt_intelligence\frontend
npm install
```

## Running the notebooks

With the `project` environment active and the dataset in place, run the notebooks in order from the repository root (`01` through `07`; `08` and `09` are independent research notebooks and can be run separately):

```powershell
conda activate project
jupyter notebook notebooks/
```

Each notebook writes a manifest that the next one reads, so the pipeline is independently re-runnable and auditable at every stage.

## Running the application

Two processes, started separately.

**Backend** (from `carbon_crunch_receipt_intelligence/backend`, with the `project` environment active):

```powershell
conda activate project
python main.py
```

The API is available at `http://127.0.0.1:8000`, with interactive docs at `http://127.0.0.1:8000/api/v1/docs`.

**Frontend** (from `carbon_crunch_receipt_intelligence/frontend`, in a separate terminal):

```powershell
npm run dev
```

Open `http://127.0.0.1:5173`.

## Model artifacts

- `carbon_crunch_receipt_intelligence/backend/app/models/receipt_fields_crf.joblib` — the trained CRF field labeler **is included** (~2 MB). Retrain it after re-running the notebook pipeline:

  ```powershell
  conda activate project
  cd carbon_crunch_receipt_intelligence\backend
  python scripts\train_crf.py --project-root ..\.. --output app\models\receipt_fields_crf.joblib
  ```

- VietOCR model weights are **not included** (binary model data). `app/vietocr_vendor/` expects pretrained weights and, after running notebook 04, a fine-tuned checkpoint. Without them, the backend still runs on Tesseract alone and reports `deep_ocr_engine: "unavailable"` at `/api/v1/health` rather than failing.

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
| GET | `/api/v1/receipts/{id}/image/{original,processed}` | Fetch a receipt's stored image |
| GET | `/api/v1/analytics/summary?receipt_ids=...` | Financial, reliability, throughput, and sustainability metrics |
| GET | `/api/v1/exports/{json,csv,xlsx}?receipt_ids=...` | Download results, optionally scoped to a session |

The synchronous `extract`/`extract-bulk` endpoints return the same response shape as the original MVP; the job/SSE endpoints are additive and power the frontend's live-progress workspace.

## Testing

```powershell
conda activate project
cd carbon_crunch_receipt_intelligence\backend
pytest -q

cd ..\frontend
npm test -- --run
npm run build
```

Backend: 50 tests covering image preprocessing/orientation regressions, OCR, reading order, CRF features and artifact round-trip, extraction, confidence/validation/parsing, currency conversion (live Frankfurter contract + cache), job/SSE event ordering and partial-failure handling, persistence, and export schemas.

Frontend: session-empty startup, upload validation, proceed-gated processing, live stage/terminal rendering from real backend events, the receipt detail modal, and the financial summary.

## Confidence and review handling

Every core field carries `value`, `confidence`, `low_confidence`, and a `status` of `ACCEPTED`, `REVIEW`, or `LOW_CONFIDENCE`. Missing information stays `null` and is flagged rather than invented.

Detected amounts are grouped by currency and never combined across currencies as a single figure. USD conversion only counts `ACCEPTED`-confidence totals with a successful Frankfurter conversion; low-confidence totals and unsupported currencies are reported separately as review-pending or excluded.

The dataset ships with no independently labeled ground truth. Notebook 06 spot-checks 15 manually transcribed receipts (`data/ground_truth_sample.json`) against the pipeline's own output for one accuracy figure that is not measured against the pipeline's own OCR engines; every other OCR/CER figure in this project is explicitly scoped as a proxy against Tesseract's own high-confidence pseudo-labels, not verified accuracy.

See `carbon_crunch_receipt_intelligence/README.md` for further application-specific detail.
