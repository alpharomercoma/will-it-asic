"use client";

import {
  type Accelerator,
  GIB,
  type Mode,
  type ModelDType,
  type ModelSpec,
  type Optimizer,
  type Verdict,
  type VerdictResult,
  evaluate,
  formatBytes,
} from "@will-it-asic/core";
import { accelerators, supportNotes } from "@will-it-asic/data";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { OccupancyMeter } from "../components/OccupancyMeter";
import { VERDICT_STYLE } from "../lib/verdict-style";

const VERDICT_ORDER: Record<Verdict, number> = {
  RUNS: 0,
  TIGHT: 1,
  UNKNOWN: 2,
  WONT_FIT: 3,
  UNSUPPORTED: 4,
};

const DTYPES: ModelDType[] = ["bf16", "fp16", "fp8", "int8", "int4"];
const OPTIMIZERS: Optimizer[] = ["adamw", "adam8bit", "sgd", "adafactor"];

interface Evaluated {
  accelerator: Accelerator;
  result: VerdictResult;
}

export function CalculatorClient() {
  const router = useRouter();
  const pathname = usePathname();
  const params = useSearchParams();

  // --- state, seeded from the URL ---
  const [modelId, setModelId] = useState(params.get("model") ?? "");
  const [model, setModel] = useState<ModelSpec | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [manual, setManual] = useState(params.get("manual") === "1");
  const [paramsB, setParamsB] = useState(params.get("p") ?? "8");
  const [layers, setLayers] = useState(params.get("L") ?? "32");
  const [hidden, setHidden] = useState(params.get("H") ?? "4096");
  const [heads, setHeads] = useState(params.get("A") ?? "32");
  const [kvHeads, setKvHeads] = useState(params.get("KV") ?? "8");

  const [mode, setMode] = useState<Mode>(
    params.get("mode") === "training" ? "training" : "inference",
  );
  const [dtype, setDtype] = useState<ModelDType | "default">(
    (params.get("dt") as ModelDType) ?? "default",
  );
  const [seqLen, setSeqLen] = useState(Number(params.get("ctx") ?? 8192));
  const [batch, setBatch] = useState(Number(params.get("b") ?? 1));
  const [optimizer, setOptimizer] = useState<Optimizer>(
    (params.get("opt") as Optimizer) ?? "adamw",
  );
  const [checkpointing, setCheckpointing] = useState(params.get("ck") === "1");
  const [chipId, setChipId] = useState(params.get("chip") ?? "tpu-v5e");

  // --- fetch model metadata from the Hub ---
  const loadModel = useCallback(async (id: string) => {
    if (!id.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`/api/model?id=${encodeURIComponent(id.trim())}`);
      const body = await res.json();
      if (!res.ok) {
        setError(body.error ?? "Could not load model.");
        setModel(null);
      } else {
        setModel(body as ModelSpec);
      }
    } catch {
      setError("Network error reaching the model API.");
    } finally {
      setLoading(false);
    }
  }, []);

  // auto-load a model id present in the URL on first mount
  const didInit = useRef(false);
  useEffect(() => {
    if (didInit.current) return;
    didInit.current = true;
    if (!manual && modelId.trim()) void loadModel(modelId);
  }, [manual, modelId, loadModel]);

  // --- assemble the effective ModelSpec ---
  const effectiveModel = useMemo<ModelSpec | null>(() => {
    const base: ModelSpec | null = manual
      ? {
          id: modelId.trim() || "custom model",
          paramsB: Number(paramsB) || 0,
          dtype: "bf16",
          numLayers: Number(layers) || undefined,
          hiddenSize: Number(hidden) || undefined,
          numAttentionHeads: Number(heads) || undefined,
          numKeyValueHeads: Number(kvHeads) || undefined,
          source: "manual",
        }
      : model;
    if (!base || !base.paramsB) return null;
    return dtype === "default" ? base : { ...base, dtype };
  }, [manual, model, modelId, paramsB, layers, hidden, heads, kvHeads, dtype]);

  // --- evaluate across every accelerator ---
  const evaluated = useMemo<Evaluated[]>(() => {
    if (!effectiveModel) return [];
    return accelerators
      .map((accelerator) => ({
        accelerator,
        result: evaluate({
          model: effectiveModel,
          accelerator,
          mode,
          seqLen,
          batchSize: batch,
          optimizer,
          activationCheckpointing: checkpointing,
          supportNotes,
        }),
      }))
      .sort(
        (a, b) =>
          VERDICT_ORDER[a.result.verdict] - VERDICT_ORDER[b.result.verdict] ||
          a.result.chipsNeeded - b.result.chipsNeeded,
      );
  }, [effectiveModel, mode, seqLen, batch, optimizer, checkpointing]);

  const featured = useMemo(
    () => evaluated.find((e) => e.accelerator.id === chipId) ?? evaluated[0],
    [evaluated, chipId],
  );

  // --- keep the URL in sync (shareable permalinks) ---
  useEffect(() => {
    const q = new URLSearchParams();
    if (manual) q.set("manual", "1");
    if (modelId.trim()) q.set("model", modelId.trim());
    if (manual) {
      q.set("p", paramsB);
      q.set("L", layers);
      q.set("H", hidden);
      q.set("A", heads);
      q.set("KV", kvHeads);
    }
    q.set("mode", mode);
    if (dtype !== "default") q.set("dt", dtype);
    q.set("ctx", String(seqLen));
    q.set("b", String(batch));
    if (mode === "training") {
      q.set("opt", optimizer);
      if (checkpointing) q.set("ck", "1");
    }
    if (featured) q.set("chip", featured.accelerator.id);
    const t = setTimeout(
      () => router.replace(`${pathname}?${q.toString()}`, { scroll: false }),
      250,
    );
    return () => clearTimeout(t);
  }, [
    manual,
    modelId,
    paramsB,
    layers,
    hidden,
    heads,
    kvHeads,
    mode,
    dtype,
    seqLen,
    batch,
    optimizer,
    checkpointing,
    featured,
    router,
    pathname,
  ]);

  return (
    <div className="mx-auto grid max-w-6xl gap-6 px-4 py-8 sm:px-6 lg:grid-cols-[360px_1fr]">
      <aside className="space-y-5">
        <ModelPanel
          {...{
            manual,
            setManual,
            modelId,
            setModelId,
            loading,
            error,
            model,
            loadModel,
            paramsB,
            setParamsB,
            layers,
            setLayers,
            hidden,
            setHidden,
            heads,
            setHeads,
            kvHeads,
            setKvHeads,
          }}
        />
        <SettingsPanel
          {...{
            mode,
            setMode,
            dtype,
            setDtype,
            seqLen,
            setSeqLen,
            batch,
            setBatch,
            optimizer,
            setOptimizer,
            checkpointing,
            setCheckpointing,
          }}
        />
      </aside>

      <section className="min-w-0 space-y-6">
        {!effectiveModel ? (
          <EmptyState />
        ) : (
          <>
            {featured && <FeaturedVerdict ev={featured} />}
            <ChipList
              evaluated={evaluated}
              selectedId={featured?.accelerator.id}
              onSelect={setChipId}
            />
          </>
        )}
      </section>
    </div>
  );
}

/* ----------------------------- input panels ----------------------------- */

function Label({ children }: { children: React.ReactNode }) {
  return <span className="eyebrow mb-1.5 block">{children}</span>;
}

function fieldClass(extra = "") {
  return `w-full rounded-md border border-line bg-paper px-3 py-2 font-mono text-sm text-ink outline-none focus:border-accent ${extra}`;
}

interface ModelPanelProps {
  manual: boolean;
  setManual: (v: boolean) => void;
  modelId: string;
  setModelId: (v: string) => void;
  loading: boolean;
  error: string | null;
  model: ModelSpec | null;
  loadModel: (id: string) => void;
  paramsB: string;
  setParamsB: (v: string) => void;
  layers: string;
  setLayers: (v: string) => void;
  hidden: string;
  setHidden: (v: string) => void;
  heads: string;
  setHeads: (v: string) => void;
  kvHeads: string;
  setKvHeads: (v: string) => void;
}

function ModelPanel(p: ModelPanelProps) {
  return (
    <div className="card p-4">
      <div className="mb-3 flex items-center justify-between">
        <h2 className="font-mono text-sm font-600">Model</h2>
        <div className="flex rounded-md border border-line p-0.5 text-xs">
          <button
            type="button"
            onClick={() => p.setManual(false)}
            className={`rounded px-2 py-0.5 ${!p.manual ? "bg-accent text-white" : "text-muted"}`}
          >
            Hugging Face
          </button>
          <button
            type="button"
            onClick={() => p.setManual(true)}
            className={`rounded px-2 py-0.5 ${p.manual ? "bg-accent text-white" : "text-muted"}`}
          >
            Manual
          </button>
        </div>
      </div>

      {!p.manual ? (
        <div>
          <Label>model id</Label>
          <div className="flex gap-2">
            <input
              value={p.modelId}
              onChange={(e) => p.setModelId(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && p.loadModel(p.modelId)}
              placeholder="meta-llama/Llama-3.1-8B"
              className={fieldClass()}
            />
            <button
              type="button"
              onClick={() => p.loadModel(p.modelId)}
              className="rounded-md bg-ink px-3 py-2 text-sm font-500 text-white hover:bg-accent-ink"
            >
              {p.loading ? "…" : "Load"}
            </button>
          </div>
          {p.error && <p className="mt-2 text-xs text-wontfit">{p.error}</p>}
          {p.model && !p.error && (
            <dl className="mt-3 grid grid-cols-2 gap-y-1 font-mono text-xs text-muted">
              <dt>params</dt>
              <dd className="text-right text-ink">
                {p.model.paramsB.toFixed(1)}B{p.model.paramsEstimated ? "*" : ""}
              </dd>
              <dt>dtype</dt>
              <dd className="text-right text-ink">{p.model.dtype}</dd>
              <dt>layers</dt>
              <dd className="text-right text-ink">{p.model.numLayers ?? "—"}</dd>
              <dt>context</dt>
              <dd className="text-right text-ink">{p.model.maxContext ?? "—"}</dd>
            </dl>
          )}
        </div>
      ) : (
        <div className="grid grid-cols-2 gap-3">
          <div className="col-span-2">
            <Label>params (billions)</Label>
            <input
              value={p.paramsB}
              onChange={(e) => p.setParamsB(e.target.value)}
              className={fieldClass()}
              inputMode="decimal"
            />
          </div>
          <div>
            <Label>layers</Label>
            <input
              value={p.layers}
              onChange={(e) => p.setLayers(e.target.value)}
              className={fieldClass()}
              inputMode="numeric"
            />
          </div>
          <div>
            <Label>hidden</Label>
            <input
              value={p.hidden}
              onChange={(e) => p.setHidden(e.target.value)}
              className={fieldClass()}
              inputMode="numeric"
            />
          </div>
          <div>
            <Label>attn heads</Label>
            <input
              value={p.heads}
              onChange={(e) => p.setHeads(e.target.value)}
              className={fieldClass()}
              inputMode="numeric"
            />
          </div>
          <div>
            <Label>kv heads</Label>
            <input
              value={p.kvHeads}
              onChange={(e) => p.setKvHeads(e.target.value)}
              className={fieldClass()}
              inputMode="numeric"
            />
          </div>
        </div>
      )}
    </div>
  );
}

interface SettingsProps {
  mode: Mode;
  setMode: (m: Mode) => void;
  dtype: ModelDType | "default";
  setDtype: (d: ModelDType | "default") => void;
  seqLen: number;
  setSeqLen: (n: number) => void;
  batch: number;
  setBatch: (n: number) => void;
  optimizer: Optimizer;
  setOptimizer: (o: Optimizer) => void;
  checkpointing: boolean;
  setCheckpointing: (b: boolean) => void;
}

const CTX_STEPS = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];

function SettingsPanel(p: SettingsProps) {
  const ctxIdx = Math.max(0, CTX_STEPS.indexOf(p.seqLen) === -1 ? 4 : CTX_STEPS.indexOf(p.seqLen));
  return (
    <div className="card p-4 space-y-4">
      <div>
        <Label>workload</Label>
        <div className="flex rounded-md border border-line p-0.5 text-sm">
          {(["inference", "training"] as Mode[]).map((m) => (
            <button
              key={m}
              type="button"
              onClick={() => p.setMode(m)}
              className={`flex-1 rounded px-2 py-1.5 capitalize ${p.mode === m ? "bg-accent text-white" : "text-muted"}`}
            >
              {m}
            </button>
          ))}
        </div>
      </div>

      <div>
        <Label>precision (quantization what-if)</Label>
        <select
          value={p.dtype}
          onChange={(e) => p.setDtype(e.target.value as ModelDType | "default")}
          className={fieldClass()}
        >
          <option value="default">model default</option>
          {DTYPES.map((d) => (
            <option key={d} value={d}>
              {d}
            </option>
          ))}
        </select>
      </div>

      <div>
        <Label>context length · {p.seqLen.toLocaleString()}</Label>
        <input
          type="range"
          min={0}
          max={CTX_STEPS.length - 1}
          value={ctxIdx}
          onChange={(e) => p.setSeqLen(CTX_STEPS[Number(e.target.value)] ?? 8192)}
          className="w-full accent-accent"
        />
      </div>

      <div>
        <Label>batch size · {p.batch}</Label>
        <input
          type="range"
          min={1}
          max={64}
          value={p.batch}
          onChange={(e) => p.setBatch(Number(e.target.value))}
          className="w-full accent-accent"
        />
      </div>

      {p.mode === "training" && (
        <>
          <div>
            <Label>optimizer</Label>
            <select
              value={p.optimizer}
              onChange={(e) => p.setOptimizer(e.target.value as Optimizer)}
              className={fieldClass()}
            >
              {OPTIMIZERS.map((o) => (
                <option key={o} value={o}>
                  {o}
                </option>
              ))}
            </select>
          </div>
          <label className="flex items-center gap-2 text-sm text-muted">
            <input
              type="checkbox"
              checked={p.checkpointing}
              onChange={(e) => p.setCheckpointing(e.target.checked)}
              className="accent-accent"
            />
            activation checkpointing
          </label>
        </>
      )}
    </div>
  );
}

/* ----------------------------- output ----------------------------- */

function EmptyState() {
  return (
    <div className="card grid min-h-[300px] place-items-center p-8 text-center">
      <div>
        <p className="font-mono text-sm text-muted">No model loaded.</p>
        <p className="mt-2 max-w-sm text-sm text-faint">
          Enter a Hugging Face model id (e.g.{" "}
          <span className="font-mono">meta-llama/Llama-3.1-8B</span>) or switch to manual entry to
          size any model.
        </p>
      </div>
    </div>
  );
}

function FeaturedVerdict({ ev }: { ev: Evaluated }) {
  const { accelerator: a, result: r } = ev;
  const style = VERDICT_STYLE[r.verdict];
  const cap = a.memory.capacityGiB.value * GIB;
  const rows = memoryRows(r);

  return (
    <div className={`card overflow-hidden border-l-4 ${style.border}`}>
      <div className={`flex flex-wrap items-center justify-between gap-3 px-5 py-4 ${style.bg}`}>
        <div>
          <div className={`font-mono text-2xl font-700 ${style.text}`}>{style.label}</div>
          <div className="mt-0.5 text-sm text-muted">{style.blurb}</div>
        </div>
        <div className="text-right">
          <div className="font-mono text-sm font-600 text-ink">{a.chipName.value}</div>
          <div className="eyebrow">
            {a.vendor} · {r.mode}
          </div>
        </div>
      </div>

      <div className="space-y-5 px-5 py-5">
        <OccupancyMeter
          perChipBytes={r.sharding.perChipBytes}
          usableBytes={r.sharding.usableBytesPerChip}
          capacityBytes={cap}
          verdict={r.verdict}
          chipsNeeded={r.chipsNeeded}
        />

        <div className="flex flex-wrap gap-x-8 gap-y-2">
          <Stat
            label="chips needed"
            value={Number.isFinite(r.chipsNeeded) ? String(r.chipsNeeded) : "—"}
          />
          <Stat label="total memory" value={formatBytes(r.memory.totalBytes)} />
          <Stat
            label="per chip"
            value={Number.isFinite(r.chipsNeeded) ? formatBytes(r.sharding.perChipBytes) : "—"}
          />
        </div>

        <div>
          <div className="eyebrow mb-2">memory breakdown</div>
          <div className="divide-y divide-line rounded-md border border-line">
            {rows.map(([label, bytes]) => (
              <div key={label} className="flex justify-between px-3 py-1.5 font-mono text-sm">
                <span className="text-muted">{label}</span>
                <span className="text-ink">{formatBytes(bytes)}</span>
              </div>
            ))}
          </div>
        </div>

        {r.reasons.length > 0 && (
          <ul className="space-y-1 text-sm text-muted">
            {r.reasons.map((reason) => (
              <li key={reason} className="flex gap-2">
                <span
                  aria-hidden
                  className={`mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full ${style.dot}`}
                />
                {reason}
              </li>
            ))}
          </ul>
        )}

        <div className="rule pt-3">
          <div className="eyebrow mb-2">sources</div>
          <ul className="space-y-1 text-xs">
            {r.citations.map((c) => (
              <li key={c.url}>
                <a
                  href={c.url}
                  target="_blank"
                  rel="noreferrer"
                  className="text-accent hover:underline"
                >
                  {c.title}
                </a>
                <span className="text-faint"> — {c.publisher}</span>
              </li>
            ))}
          </ul>
          <p className="mt-3 font-mono text-[0.7rem] text-faint">
            Estimate · batch {r.assumptions.batchSize} · ctx {r.assumptions.seqLen.toLocaleString()}{" "}
            · {Math.round(r.assumptions.usableFraction * 100)}% usable
            {r.assumptions.optimizer ? ` · ${r.assumptions.optimizer}` : ""}
          </p>
        </div>
      </div>
    </div>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div>
      <div className="eyebrow">{label}</div>
      <div className="font-mono text-lg font-600 text-ink">{value}</div>
    </div>
  );
}

function ChipList({
  evaluated,
  selectedId,
  onSelect,
}: {
  evaluated: Evaluated[];
  selectedId?: string;
  onSelect: (id: string) => void;
}) {
  return (
    <div className="card overflow-hidden">
      <div className="border-b border-line px-5 py-3">
        <h3 className="font-mono text-sm font-600">All accelerators</h3>
        <p className="text-xs text-faint">Ranked best-fit first for this model and workload.</p>
      </div>
      <ul className="divide-y divide-line">
        {evaluated.map(({ accelerator: a, result: r }) => {
          const style = VERDICT_STYLE[r.verdict];
          const selected = a.id === selectedId;
          return (
            <li key={a.id}>
              <button
                type="button"
                onClick={() => onSelect(a.id)}
                className={`flex w-full items-center gap-3 px-5 py-2.5 text-left transition-colors hover:bg-paper ${selected ? "bg-paper" : ""}`}
              >
                <span aria-hidden className={`h-2 w-2 shrink-0 rounded-full ${style.dot}`} />
                <span className="min-w-0 flex-1">
                  <span className="block truncate font-mono text-sm text-ink">
                    {a.chipName.value}
                  </span>
                  <span className="eyebrow">
                    {a.vendor} · {a.memory.capacityGiB.value} GiB
                  </span>
                </span>
                <span className={`font-mono text-xs font-600 ${style.text}`}>{style.label}</span>
                <span className="w-16 text-right font-mono text-xs text-muted">
                  {Number.isFinite(r.chipsNeeded) ? `${r.chipsNeeded}×` : "—"}
                </span>
              </button>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function memoryRows(r: VerdictResult): [string, number][] {
  const b = r.memory.breakdown;
  if ("modelStates" in b) {
    return [
      ["weights", b.weights],
      ["gradients", b.gradients],
      ["optimizer", b.optimizerStates],
      ["activations", b.activations],
      ["overhead", b.overhead],
      ["total", b.total],
    ];
  }
  return [
    ["weights", b.weights],
    ["kv cache", b.kvCache],
    ["overhead", b.overhead],
    ["total", b.total],
  ];
}
