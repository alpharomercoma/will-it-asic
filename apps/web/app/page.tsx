import { type ModelSpec, evaluate, formatBytes } from "@will-it-asic/core";
import { accelerators, getAcceleratorById, supportNotes } from "@will-it-asic/data";
import Link from "next/link";
import { Suspense } from "react";
import { CalculatorClient } from "./calculator/CalculatorClient";
import { VERDICT_STYLE } from "./lib/verdict-style";

const DEMO_MODEL: ModelSpec = {
  id: "meta-llama/Llama-3.1-70B",
  paramsB: 70,
  dtype: "bf16",
  hiddenSize: 8192,
  numLayers: 80,
  numAttentionHeads: 64,
  numKeyValueHeads: 8,
  headDim: 128,
  maxContext: 131072,
  source: "manual",
};
const DEMO_CHIPS = ["tpu-v7", "h200-sxm", "trainium2", "tpu-v5e", "gaudi3", "rtx-4090"];

const vendorCount = new Set(accelerators.map((a) => a.vendor)).size;

export default function Home() {
  const examples = DEMO_CHIPS.map((id) => getAcceleratorById(id))
    .filter((a) => a !== undefined)
    .map((accelerator) => ({
      accelerator,
      result: evaluate({
        model: DEMO_MODEL,
        accelerator,
        mode: "inference",
        seqLen: 8192,
        supportNotes,
      }),
    }));

  return (
    <div>
      {/* Hero */}
      <section className="grid-bg border-b border-line">
        <div className="mx-auto max-w-6xl px-4 py-20 sm:px-6">
          <span className="eyebrow">vendor-neutral · open source</span>
          <h1 className="mt-4 max-w-3xl text-balance text-4xl font-700 leading-[1.05] tracking-tight sm:text-6xl">
            Will your model run on an <span className="text-accent">ASIC</span>?
          </h1>
          <p className="mt-5 max-w-2xl text-lg leading-relaxed text-muted">
            A calculator and reference for AI accelerators: Google TPU, AWS Trainium, and Intel
            Gaudi, measured against the GPUs you already know. It answers two questions, for
            training and inference: does the model <span className="font-mono text-ink">fit</span>,
            and will the <span className="font-mono text-ink">compiler run it</span>. Every number
            links to a source.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <Link
              href="#calculator"
              className="rounded-md bg-ink px-5 py-2.5 text-sm font-500 text-white transition-colors hover:bg-accent-ink"
            >
              Open the calculator
            </Link>
            <Link
              href="/compare"
              className="rounded-md border border-line-strong px-5 py-2.5 text-sm font-500 text-ink transition-colors hover:border-ink"
            >
              Compare chips
            </Link>
          </div>
        </div>
      </section>

      {/* Calculator: the tool leads the page */}
      <section id="calculator" className="border-b border-line">
        <div className="mx-auto max-w-6xl px-4 pt-10 sm:px-6">
          <span className="eyebrow">the calculator</span>
          <h2 className="mt-2 text-2xl font-700 tracking-tight">Will it run?</h2>
          <p className="mt-1 max-w-2xl text-sm text-muted">
            Search a model, pick a workload, and see whether it fits, how many chips it needs, the
            smallest configuration that holds it, and a cited cost. ASICs first.
          </p>
        </div>
        <Suspense
          fallback={<div className="mx-auto max-w-6xl px-4 py-10 text-muted sm:px-6">Loading…</div>}
        >
          <CalculatorClient />
        </Suspense>
      </section>

      {/* Live example */}
      <section className="mx-auto max-w-6xl px-4 py-14 sm:px-6">
        <div className="flex items-baseline justify-between">
          <h2 className="text-xl font-600 tracking-tight">Llama-3.1-70B, served in bf16</h2>
          <span className="eyebrow hidden sm:block">inference · 8K context</span>
        </div>
        <p className="mt-1 text-sm text-muted">
          The same model, sized across six accelerators. Computed live by the engine that powers the
          calculator.
        </p>

        <ul className="mt-6 grid gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {examples.map(({ accelerator: a, result: r }) => {
            const style = VERDICT_STYLE[r.verdict];
            // "Fits in memory" covers RUNS, TIGHT, and UNKNOWN (compiler unconfirmed but it holds).
            const fitsMemory =
              r.verdict === "RUNS" || r.verdict === "TIGHT" || r.verdict === "UNKNOWN";
            const fill =
              fitsMemory && Number.isFinite(r.occupancyFraction)
                ? Math.min(100, Math.max(4, r.occupancyFraction * 100))
                : 100;
            // Never show a bare chip count next to "Won't fit"; say what it would take instead.
            const chipLabel = !Number.isFinite(r.chipsNeeded)
              ? "over capacity"
              : fitsMemory
                ? `${r.chipsNeeded} chip${r.chipsNeeded > 1 ? "s" : ""}`
                : `needs ${r.chipsNeeded}`;
            return (
              <li key={a.id} className={`card border-l-4 p-4 ${style.border}`}>
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-sm font-600">{a.chipName.value}</span>
                  <span className={`font-mono text-xs font-700 ${style.text}`}>{style.label}</span>
                </div>
                <div className="mt-3 h-2 w-full overflow-hidden rounded bg-paper">
                  <div className={`h-full ${style.dot}`} style={{ width: `${fill}%` }} />
                </div>
                <div className="mt-2 flex justify-between font-mono text-xs text-muted">
                  <span>{a.memory.capacityGiB.value} GiB/chip</span>
                  <span className={fitsMemory ? "" : `font-600 ${style.text}`}>{chipLabel}</span>
                </div>
              </li>
            );
          })}
        </ul>
        <p className="mt-4 font-mono text-xs text-muted">
          ~
          {formatBytes(
            evaluate({
              model: DEMO_MODEL,
              accelerator: getAcceleratorById("h200-sxm")!,
              mode: "inference",
              seqLen: 8192,
              supportNotes,
            }).memory.totalBytes,
          )}{" "}
          total in bf16. Quantize, change the context, or switch to training in the calculator.
        </p>
      </section>

      {/* What we check */}
      <section className="border-t border-line bg-surface">
        <div className="mx-auto max-w-6xl px-4 py-14 sm:px-6">
          <h2 className="text-xl font-600 tracking-tight">What "will it run" actually means</h2>
          <div className="mt-8 grid gap-8 md:grid-cols-3">
            <Check
              n="memory"
              title="Does it fit?"
              body="Weights and KV cache, plus gradients and optimizer state for training. Each is sized per dtype and sharded across chips with ZeRO/FSDP, then turned into a chip count."
            />
            <Check
              n="compiler"
              title="Will the stack run it?"
              body="A model can fit in memory and still fail to compile. We check the XLA, AWS Neuron, and Intel Gaudi stacks, plus curated, cited notes for popular models."
            />
            <Check
              n="sources"
              title="Can you trust it?"
              body="Every spec (memory, bandwidth, compute, price) links to the vendor's own documentation. A test fails the build if any number is uncited."
            />
          </div>
        </div>
      </section>

      {/* Coverage */}
      <section className="mx-auto max-w-6xl px-4 py-14 sm:px-6">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <div className="font-mono text-4xl font-700">{accelerators.length}</div>
            <div className="eyebrow mt-1">accelerators · {vendorCount} vendors</div>
          </div>
          <p className="max-w-md text-sm text-muted">
            Google TPU (v1 through Ironwood), AWS Trainium and Inferentia, Intel Gaudi 1 to 3, and
            NVIDIA GPUs from the RTX 4090 to the B200, all on one comparable schema.
          </p>
        </div>
      </section>
    </div>
  );
}

function Check({ n, title, body }: { n: string; title: string; body: string }) {
  return (
    <div>
      <div className="eyebrow">{n}</div>
      <h3 className="mt-2 text-lg font-600">{title}</h3>
      <p className="mt-2 text-sm leading-relaxed text-muted">{body}</p>
    </div>
  );
}
