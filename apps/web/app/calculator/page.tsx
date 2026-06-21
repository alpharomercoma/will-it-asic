import type { Metadata } from "next";
import { Suspense } from "react";
import { CalculatorClient } from "./CalculatorClient";

export const metadata: Metadata = {
  title: "Calculator — will-it-asic",
  description:
    "Will your model run on a TPU, Trainium, Gaudi, or GPU? Memory fit plus compiler compatibility, for training and inference.",
};

export default function CalculatorPage() {
  return (
    <div>
      <header className="border-b border-line">
        <div className="mx-auto max-w-6xl px-4 py-8 sm:px-6">
          <span className="eyebrow">calculator</span>
          <h1 className="mt-2 text-3xl font-700 tracking-tight">Will it run?</h1>
          <p className="mt-2 max-w-2xl text-muted">
            Pick a model and a workload. We size memory (weights, KV cache, optimizer state), shard
            it across chips, and check whether the compiler stack actually supports it.
          </p>
        </div>
      </header>
      <Suspense
        fallback={<div className="mx-auto max-w-6xl px-4 py-10 text-muted sm:px-6">Loading…</div>}
      >
        <CalculatorClient />
      </Suspense>
    </div>
  );
}
