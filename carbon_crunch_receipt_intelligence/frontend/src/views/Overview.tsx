import ReceiptTable from "../components/ReceiptTable";
import type { Receipt, Summary } from "../types";


export default function Overview({ summary, receipts, onProcess }: { summary: Summary | null; receipts: Receipt[]; onProcess: () => void }) {
  const confidence = Math.round((summary?.average_ocr_confidence ?? 0) * 100);
  const carbon = summary?.sustainability.net_avoided_kg_co2e ?? 0;
  return (
    <div className="view-stack">
      <section className="hero">
        <div>
          <span className="eyebrow">Receipt intelligence · operational workspace</span>
          <h1>Make every receipt accountable.</h1>
          <p>Turn inconsistent receipt images into structured, review-ready records—without hiding uncertainty.</p>
          <button className="primary" onClick={onProcess}>Process new receipts <span aria-hidden="true">→</span></button>
        </div>
        <div className="hero-orbit" aria-label="Estimated carbon efficiency">
          <span>Estimated net avoided</span>
          <strong>{carbon.toFixed(3)}</strong>
          <small>kg CO₂e · assumption-based</small>
        </div>
      </section>

      <section className="metrics" aria-label="Operational metrics">
        <article><span>Documents processed</span><strong>{summary?.transactions ?? 0}</strong><small>Receipts in the active store</small></article>
        <article><span>Totals detected</span><strong>{summary?.detected_total_count ?? 0} / {summary?.transactions ?? 0}</strong><small>Currency amounts stay separated</small></article>
        <article><span>Average OCR confidence</span><strong>{confidence}%</strong><small>{summary?.low_confidence_fields ?? 0} fields require review</small></article>
        <article><span>Average processing time</span><strong>{summary?.average_processing_ms ?? 0}<em> ms</em></strong><small>Per receipt on this device</small></article>
      </section>

      <section className="split-grid">
        <article className="panel sustainability-panel">
          <div className="panel-heading"><div><span className="eyebrow">Sustainability signal</span><h2>Digital workflow impact</h2></div><span className="estimate-badge">Modeled estimate</span></div>
          <div className="carbon-number"><strong>{carbon.toFixed(4)}</strong><span>kg CO₂e estimated net avoided</span></div>
          <div className="impact-track"><span style={{ width: `${Math.min(100, carbon * 100)}%` }} /></div>
          <p>Paper baseline minus estimated OCR energy. Assumptions are visible in Analytics and configurable by your sustainability team.</p>
        </article>
        <article className="panel action-panel">
          <span className="eyebrow">Quality queue</span><h2>Review what the model cannot prove</h2>
          <strong>{summary?.low_confidence_fields ?? 0}</strong><p>fields below the 70% confidence threshold.</p>
          <button className="secondary" onClick={onProcess}>Open processing workspace</button>
        </article>
      </section>

      <section className="panel">
        <div className="panel-heading"><div><span className="eyebrow">Latest records</span><h2>Receipt register</h2></div><button className="text-button" onClick={onProcess}>Add receipts</button></div>
        <ReceiptTable receipts={receipts.slice(0, 8)} />
      </section>
    </div>
  );
}
