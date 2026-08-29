import { useState } from "react";

import type { Receipt } from "../types";
import ReceiptDetailModal from "./ReceiptDetailModal";

const money = (value: string | number | null, currency: string | null) =>
  value === null ? "—" : `${currency ?? ""} ${Number(value).toFixed(2)}`.trim();

export default function ReceiptTable({ receipts }: { receipts: Receipt[] }) {
  const [selected, setSelected] = useState<Receipt | null>(null);

  if (!receipts.length) {
    return <div className="empty-state"><span aria-hidden="true">▤</span><h3>No receipts yet</h3><p>Processed documents will appear here with review signals intact.</p></div>;
  }

  return (
    <div className="table-shell">
      <table>
        <caption className="sr-only">Processed receipt results</caption>
        <thead><tr><th>Receipt</th><th>Vendor</th><th>Date</th><th>Total</th><th>Confidence</th><th>OCR engine</th><th>Status</th><th>View</th></tr></thead>
        <tbody>
          {receipts.map((receipt) => {
            const review = receipt.warnings.length > 0;
            const deepOcr = receipt.metadata?.deep_ocr_applied === true;
            return (
              <tr key={receipt.id}>
                <td><span className="file-mark" aria-hidden="true">R</span>{receipt.source_file}</td>
                <td>{receipt.store_name.value ?? "Unknown vendor"}</td>
                <td>{receipt.date.value ?? "Not detected"}</td>
                <td>{money(receipt.total_amount.value, receipt.currency)}</td>
                <td><span className="confidence-value">{Math.round(receipt.total_amount.confidence * 100)}%</span></td>
                <td><span className={`engine-badge ${deepOcr ? "deep" : "standard"}`}>{deepOcr ? "Deep OCR" : "Standard"}</span></td>
                <td><span className={`status ${review ? "review" : "verified"}`}>{review ? "Review" : "Verified"}</span></td>
                <td><button className="text-button" onClick={() => setSelected(receipt)} aria-label={`View ${receipt.source_file} details`}>View</button></td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {selected && <ReceiptDetailModal receipt={selected} onClose={() => setSelected(null)} />}
    </div>
  );
}
