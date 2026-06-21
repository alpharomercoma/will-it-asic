import { accelerators } from "@will-it-asic/data";
import type { Metadata } from "next";
import { CompareClient } from "./CompareClient";

export const metadata: Metadata = {
  title: "Compare — will-it-asic",
  description:
    "Apples-to-apples specs for AI ASICs (TPU, Trainium, Gaudi) and GPUs. Sortable, with a source for every value.",
};

export default function ComparePage() {
  return (
    <div>
      <header className="border-b border-line">
        <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
          <span className="eyebrow">compare</span>
          <h1 className="mt-2 text-3xl font-700 tracking-tight">Every chip, one schema</h1>
          <p className="mt-2 max-w-2xl text-muted">
            ASICs and GPUs side by side. Sort by any column. Every number links to the vendor's own
            documentation.
          </p>
        </div>
      </header>
      <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
        <CompareClient data={accelerators} />
      </div>
    </div>
  );
}
