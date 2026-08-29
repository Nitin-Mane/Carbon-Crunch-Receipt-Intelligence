import type { Summary } from "../types";


export default function Analytics({ summary }: { summary: Summary | null }) {
  const stores = Object.entries(summary?.spend_by_store ?? {}).sort((a, b) => b[1] - a[1]);
  const maximum = Math.max(...stores.map(([, value]) => value), 1);
  const sustainability = summary?.sustainability;
  const confidence = Math.round((summary?.average_ocr_confidence ?? 0) * 100);
  const currencies = Object.entries(summary?.spend_by_currency ?? {});
  return (
    <div className="view-stack">
      <header className="page-heading"><span className="eyebrow">Decision support</span><h1>Analytical dashboard</h1><p>Financial patterns, extraction reliability, throughput, and transparent impact assumptions in one view.</p></header>
      <section className="metrics"><article><span>Totals detected</span><strong>{summary?.detected_total_count ?? 0} / {summary?.transactions ?? 0}</strong><small>Across processed receipts</small></article><article><span>Currency totals</span><div className="currency-totals">{currencies.length ? currencies.map(([currency, amount]) => <strong key={currency}>{currency} {amount.toFixed(2)}</strong>) : <strong>None</strong>}</div><small>Never converted or combined</small></article><article><span>Review queue</span><strong>{summary?.low_confidence_fields ?? 0}</strong><small>Fields below 70%</small></article><article><span>Net avoided estimate</span><strong>{(sustainability?.net_avoided_kg_co2e ?? 0).toFixed(3)}<em> kg</em></strong><small>CO₂e, modeled</small></article></section>
      <section className="panel financial-summary">
        <div className="panel-heading"><div><span className="eyebrow">Financial summary</span><h2>USD spend (confidence-gated)</h2></div></div>
        <div className="usd-summary-grid">
          <div className="usd-figure"><strong>${(summary?.usd_summary.converted_total ?? 0).toFixed(2)}</strong><span>Converted spend, {summary?.usd_summary.converted_count ?? 0} receipt{summary?.usd_summary.converted_count === 1 ? "" : "s"}</span></div>
          <div className="usd-figure muted"><strong>{summary?.usd_summary.review_pending_count ?? 0}</strong><span>Awaiting review (low-confidence total)</span></div>
          <div className="usd-figure muted"><strong>{summary?.usd_summary.excluded_count ?? 0}</strong><span>Excluded (currency unsupported or conversion failed)</span></div>
        </div>
        <p className="muted">{summary?.usd_summary.note}</p>
      </section>
      <section className="analytics-grid">
        <article className="panel"><span className="eyebrow">Vendor distribution</span><h2>Detected amounts by store</h2><p className="muted">Currency values are shown as extracted and are not converted.</p><div className="bar-chart">{stores.length ? stores.map(([store, value]) => <div className="bar-row" key={store}><div><span>{store}</span><strong>{value.toFixed(2)}</strong></div><i><span style={{ width: `${(value / maximum) * 100}%` }} /></i></div>) : <p className="muted">No extracted totals available.</p>}</div></article>
        <article className="panel confidence-panel"><span className="eyebrow">Reliability</span><h2>OCR confidence health</h2><div className="confidence-ring" style={{ background: `conic-gradient(#54d97a ${confidence}%, #dce7df 0)` }}><div><strong>{confidence}%</strong><span>average</span></div></div><p>{summary?.low_confidence_fields ?? 0} critical fields remain in the review queue.</p></article>
      </section>
      <section className="panel assumptions"><div><span className="eyebrow">Carbon accounting note</span><h2>An estimate you can audit</h2><p>The dashboard does not present modeled savings as measured emissions. Replace these defaults with Carbon Crunch-approved factors when available.</p></div><dl><div><dt>Paper receipt baseline</dt><dd>{sustainability?.assumptions.paper_receipt_kg_co2e ?? 0} kg CO₂e / receipt</dd></div><div><dt>OCR device power</dt><dd>{sustainability?.assumptions.device_power_watts ?? 0} W</dd></div><div><dt>Grid intensity</dt><dd>{sustainability?.assumptions.grid_kg_co2e_per_kwh ?? 0} kg CO₂e / kWh</dd></div><div><dt>Processing emissions</dt><dd>{(sustainability?.processing_kg_co2e ?? 0).toFixed(6)} kg CO₂e</dd></div></dl></section>
    </div>
  );
}
