import { useEffect, useRef, useState } from "react";

import type { Receipt } from "../types";

const money = (value: string | number | null, currency: string | null) =>
  value === null ? "—" : `${currency ?? ""} ${Number(value).toFixed(2)}`.trim();

const statusLabel = (status?: string | null, lowConfidence?: boolean) =>
  status ?? (lowConfidence ? "REVIEW" : "ACCEPTED");

/**
 * Per-receipt detail popup: left side is the OCR image (original/processed
 * toggle), right side is the extracted text and structured fields with
 * their evidence -- exactly the "left image, right text" comparison the
 * table's View action is for.
 */
export default function ReceiptDetailModal({ receipt, onClose }: { receipt: Receipt; onClose: () => void }) {
  const [imageVariant, setImageVariant] = useState<"processed" | "original">("processed");
  const dialogRef = useRef<HTMLDivElement>(null);
  const closeButtonRef = useRef<HTMLButtonElement>(null);
  const previouslyFocused = useRef<Element | null>(null);

  useEffect(() => {
    previouslyFocused.current = document.activeElement;
    closeButtonRef.current?.focus();
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      if (previouslyFocused.current instanceof HTMLElement) previouslyFocused.current.focus();
    };
  }, [onClose]);

  const hasImage = Boolean(receipt.images?.processed || receipt.images?.original);
  const imageUrl = hasImage ? `/api/v1/receipts/${receipt.id}/image/${imageVariant}` : null;

  return (
    <div className="modal-backdrop" onMouseDown={(event) => { if (event.target === event.currentTarget) onClose(); }}>
      <div className="modal-dialog" role="dialog" aria-modal="true" aria-labelledby="receipt-modal-title" ref={dialogRef}>
        <header className="modal-header">
          <div>
            <span className="eyebrow">Receipt detail</span>
            <h2 id="receipt-modal-title">{receipt.source_file}</h2>
          </div>
          <button ref={closeButtonRef} className="icon-button" aria-label="Close receipt detail" onClick={onClose}>×</button>
        </header>
        <div className="modal-body">
          <section className="modal-image-pane" aria-label="OCR image">
            {hasImage ? (
              <>
                <div className="image-toggle" role="tablist" aria-label="Image version">
                  <button role="tab" aria-selected={imageVariant === "processed"} className={imageVariant === "processed" ? "active" : ""} onClick={() => setImageVariant("processed")}>Processed (OCR input)</button>
                  <button role="tab" aria-selected={imageVariant === "original"} className={imageVariant === "original" ? "active" : ""} onClick={() => setImageVariant("original")}>Original</button>
                </div>
                <img src={imageUrl ?? undefined} alt={`${imageVariant} scan of ${receipt.source_file}`} />
              </>
            ) : (
              <div className="empty-state small"><span aria-hidden="true">▤</span><p>No stored image for this receipt.</p></div>
            )}
          </section>
          <section className="modal-text-pane" aria-label="Extracted text and fields">
            <div className="field-grid">
              <div className="field-card">
                <span className="field-label">Store</span>
                <strong>{receipt.store_name.value ?? "Not detected"}</strong>
                <span className={`status ${statusLabel(receipt.store_name.status, receipt.store_name.low_confidence).toLowerCase()}`}>{statusLabel(receipt.store_name.status, receipt.store_name.low_confidence)}</span>
              </div>
              <div className="field-card">
                <span className="field-label">Date</span>
                <strong>{receipt.date.value ?? "Not detected"}</strong>
                <span className={`status ${statusLabel(receipt.date.status, receipt.date.low_confidence).toLowerCase()}`}>{statusLabel(receipt.date.status, receipt.date.low_confidence)}</span>
              </div>
              <div className="field-card">
                <span className="field-label">Total</span>
                <strong>{money(receipt.total_amount.value, receipt.currency)}</strong>
                <span className={`status ${statusLabel(receipt.total_amount.status, receipt.total_amount.low_confidence).toLowerCase()}`}>{statusLabel(receipt.total_amount.status, receipt.total_amount.low_confidence)}</span>
              </div>
              {receipt.currency_conversion?.converted && (
                <div className="field-card">
                  <span className="field-label">USD</span>
                  <strong>${Number(receipt.currency_conversion.usd_amount).toFixed(2)}</strong>
                  <span className="status accepted">rate {Number(receipt.currency_conversion.rate).toFixed(4)} ({receipt.currency_conversion.rate_date})</span>
                </div>
              )}
            </div>

            <strong className="section-label">Items</strong>
            {receipt.items.length ? (
              <ul className="item-list">{receipt.items.map((item, index) => <li key={`${item.name}-${index}`}><span>{item.name}</span><span>{item.price.toFixed(2)}</span></li>)}</ul>
            ) : <p className="muted">No line items confidently detected.</p>}

            {!!receipt.validation?.length && (
              <>
                <strong className="section-label">Validation</strong>
                <ul className="validation-list">
                  {receipt.validation.map((check) => (
                    <li key={check.code} className={check.passed ? "passed" : "failed"}>
                      <span aria-hidden="true">{check.passed ? "✓" : "!"}</span>{check.message}
                    </li>
                  ))}
                </ul>
              </>
            )}

            <strong className="section-label">Raw OCR text</strong>
            <pre className="ocr-text">{receipt.raw_text || "No readable text"}</pre>
          </section>
        </div>
      </div>
    </div>
  );
}
