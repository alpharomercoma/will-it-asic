"use client";

import {
  type Accelerator,
  type ConfigCost,
  GIB,
  type KvCacheDtype,
  type Mode,
  type ModelDType,
  type ModelSpec,
  type Optimizer,
  type TrainingMethod,
  type Verdict,
  type VerdictResult,
  evaluate,
  formatBytes,
} from "@will-it-asic/core";
import {
  accelerators,
  supportNotes,
  techniqueSupportNotes,
  trainingMethods,
} from "@will-it-asic/data";
import { usePathname, useRouter, useSearchParams } from "next/navigation";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { OccupancyMeter } from "../components/OccupancyMeter";
import { VERDICT_STYLE } from "../lib/verdict-style";

const VENDOR_ORDER: Record<string, number> = {
  google: 0,
  aws: 1,
  intel: 2,
  nvidia: 3,
  amd: 4,
  other: 5,
};

/** Lower = better fit, so the board floats "what runs" to the top. */
const FIT_RANK: Record<Verdict, number> = {
  RUNS: 0,
  TIGHT: 1,
  UNKNOWN: 2,
  WONT_FIT: 3,
  UNSUPPORTED: 4,
};

const DTYPES: ModelDType[] = ["bf16", "fp16", "fp8", "int8", "int4"];
const OPTIMIZERS: Optimizer[] = ["adamw", "adam8bit", "sgd", "adafactor"];
const METHODS: TrainingMethod[] = ["pretrain", "full-finetune", "lora", "qlora"];
const KV_DTYPES: KvCacheDtype[] = ["bf16", "fp16", "fp8", "int8"];
const TP_OPTIONS = [0, 2, 4, 8, 16];
const VENDOR_LABEL: Record<string, string> = {
  google: "Google TPU",
  aws: "AWS",
  intel: "Intel Gaudi",
  nvidia: "NVIDIA",
};

/**
 * Seeded on first load so the calculator shows a real answer immediately instead
 * of an empty prompt. These are Llama 3.1 8B's published architecture values
 * (Hugging Face config.json), not estimates.
 */
const DEFAULT_MODEL: ModelSpec = {
  id: "meta-llama/Llama-3.1-8B",
  paramsB: 8.03,
  dtype: "bf16",
  hiddenSize: 4096,
  numLayers: 32,
  numAttentionHeads: 32,
  numKeyValueHeads: 8,
  headDim: 128,
  maxContext: 131072,
  source: "hf-auto",
};

type KindFilter = "asic" | "gpu" | "all";

interface Evaluated {
  accelerator: Accelerator;
  result: VerdictResult;
}

/** One rentable size, with its own occupancy/fit/cost, for the size ladder. */
interface LadderRow {
  id: string;
  name: string;
  chips: number;
  occupancy: number;
  fits: boolean;
  cost?: ConfigCost;
}

interface Suggestion {
  id: string;
  downloads?: number;
}

export function CalculatorClient() {
  const router = useRouter();
  const pathname = usePathname();
  const params = useSearchParams();

  // --- state, seeded from the URL (falling back to a real default model) ---
  const urlModel = params.get("model");
  const [modelId, setModelId] = useState(urlModel ?? DEFAULT_MODEL.id);
  const [model, setModel] = useState<ModelSpec | null>(urlModel ? null : DEFAULT_MODEL);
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
  const [method, setMethod] = useState<TrainingMethod>(
    (params.get("method") as TrainingMethod) ?? "lora",
  );
  const [loraRank, setLoraRank] = useState(Number(params.get("r") ?? 16));
  const [optimizer, setOptimizer] = useState<Optimizer>(
    (params.get("opt") as Optimizer) ?? "adamw",
  );
  const [checkpointing, setCheckpointing] = useState(params.get("ck") === "1");
  const [kvDtype, setKvDtype] = useState<KvCacheDtype | "default">(
    (params.get("kv") as KvCacheDtype) ?? "default",
  );
  const [tensorParallel, setTensorParallel] = useState(Number(params.get("tp") ?? 0));

  const [kindFilter, setKindFilter] = useState<KindFilter>(
    (["asic", "gpu", "all"] as const).includes(params.get("kind") as KindFilter)
      ? (params.get("kind") as KindFilter)
      : "asic",
  );
  const [vendorFilter, setVendorFilter] = useState<string>(params.get("ven") ?? "all");
  const [chipId, setChipId] = useState(params.get("chip") ?? "tpu-v5e");
  const [configId, setConfigId] = useState<string | undefined>(params.get("cfg") ?? undefined);

  // Custom hardware ("will it fit on my own device"): the user's own specs.
  const [customVram, setCustomVram] = useState(params.get("cv") ?? "");
  const [customChips, setCustomChips] = useState(params.get("cc") ?? "1");
  const [customBw, setCustomBw] = useState(params.get("cb") ?? "");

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
        setModelId(id.trim());
      }
    } catch {
      setError("Network error reaching the model API.");
    } finally {
      setLoading(false);
    }
  }, []);

  // Auto-load a model id present in the URL on first mount. The seeded default
  // model already has its full spec, so it needs no network round-trip.
  const didInit = useRef(false);
  useEffect(() => {
    if (didInit.current) return;
    didInit.current = true;
    if (!manual && urlModel?.trim()) void loadModel(urlModel);
  }, [manual, urlModel, loadModel]);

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

  const evalOptions = useMemo(
    () => ({
      mode,
      seqLen,
      batchSize: batch,
      method: mode === "training" ? method : undefined,
      loraRank,
      optimizer,
      activationCheckpointing: checkpointing,
      kvDtype: mode === "inference" && kvDtype !== "default" ? kvDtype : undefined,
      tensorParallel: mode === "inference" && tensorParallel > 0 ? tensorParallel : undefined,
      supportNotes,
      techniqueSupportNotes,
    }),
    [mode, seqLen, batch, method, loraRank, optimizer, checkpointing, kvDtype, tensorParallel],
  );

  // A user-defined accelerator. Its specs are the user's own input, not a cited
  // dataset entry (flagged as such), so evaluate() runs on it like any chip.
  const customChip = useMemo<Accelerator | null>(() => {
    const vram = Number(customVram);
    if (!Number.isFinite(vram) || vram <= 0) return null;
    const chips = Math.max(1, Math.floor(Number(customChips) || 1));
    const bw = Number(customBw);
    const src = {
      url: "https://huggingface.co",
      title: "Your input",
      publisher: "custom hardware",
    };
    return {
      id: "custom",
      kind: "gpu",
      vendor: "other",
      family: "Custom",
      generation: "your hardware",
      chipName: { value: `Custom · ${vram} GiB/device`, source: src },
      releaseYear: { value: 2026, source: src },
      availability: { value: "purchasable", source: src },
      workloads: ["training", "inference"],
      compute: {},
      memory: {
        capacityGiB: { value: vram, source: src },
        type: { value: "HBM", source: src },
        bandwidthGBs: bw > 0 ? { value: bw, source: src } : undefined,
      },
      scale: { scaleUnitName: "custom", chipsPerScaleUnit: { value: chips, source: src } },
      software: { compiler: "cuda", frameworks: ["pytorch"], source: src },
      sources: [src],
    } as Accelerator;
  }, [customVram, customChips, customBw]);

  // --- evaluate every accelerator once (the board filters/sorts a copy) ---
  const evaluatedAll = useMemo<Evaluated[]>(() => {
    if (!effectiveModel) return [];
    const chips = customChip ? [customChip, ...accelerators] : accelerators;
    return chips.map((accelerator) => ({
      accelerator,
      result: evaluate({ model: effectiveModel, accelerator, ...evalOptions }),
    }));
  }, [effectiveModel, evalOptions, customChip]);

  // The board: filtered by kind + vendor, sorted "what fits" first, then cheapest.
  const boardItems = useMemo<Evaluated[]>(() => {
    return evaluatedAll
      .filter((e) => kindFilter === "all" || e.accelerator.kind === kindFilter)
      .filter((e) => vendorFilter === "all" || e.accelerator.vendor === vendorFilter)
      .slice()
      .sort((a, b) => {
        const fr = FIT_RANK[a.result.verdict] - FIT_RANK[b.result.verdict];
        if (fr !== 0) return fr;
        const ca = cheapest(a.result);
        const cb = cheapest(b.result);
        if (ca !== cb) return ca - cb;
        return (
          (VENDOR_ORDER[a.accelerator.vendor] ?? 9) - (VENDOR_ORDER[b.accelerator.vendor] ?? 9) ||
          a.accelerator.releaseYear.value - b.accelerator.releaseYear.value
        );
      });
  }, [evaluatedAll, kindFilter, vendorFilter]);

  const fitCount = useMemo(
    () =>
      boardItems.filter((e) => e.result.verdict === "RUNS" || e.result.verdict === "TIGHT").length,
    [boardItems],
  );

  // The detail chip is looked up across ALL accelerators (even if filtered out).
  const featured = useMemo(
    () => evaluatedAll.find((e) => e.accelerator.id === chipId) ?? boardItems[0] ?? evaluatedAll[0],
    [evaluatedAll, boardItems, chipId],
  );

  // Re-evaluate the featured chip at the selected size so the verdict reflects it.
  const featuredResult = useMemo<VerdictResult | null>(() => {
    if (!featured || !effectiveModel) return null;
    if (!configId) return featured.result;
    return evaluate({
      model: effectiveModel,
      accelerator: featured.accelerator,
      ...evalOptions,
      configurationId: configId,
    });
  }, [featured, effectiveModel, evalOptions, configId]);

  // The size ladder: evaluate the featured chip at each configuration so every
  // rentable size shows its own occupancy, fit, and cost, side by side.
  const ladder = useMemo<LadderRow[]>(() => {
    if (!featured || !effectiveModel) return [];
    const a = featured.accelerator;
    return (a.configurations ?? []).map((c) => {
      const res = evaluate({
        model: effectiveModel,
        accelerator: a,
        ...evalOptions,
        configurationId: c.id,
      });
      const outcome = res.selectedConfiguration;
      return {
        id: c.id,
        name: c.name,
        chips: c.chips.value,
        occupancy: outcome?.occupancyFraction ?? res.occupancyFraction,
        fits: outcome?.fits ?? false,
        cost: outcome?.cost,
      };
    });
  }, [featured, effectiveModel, evalOptions]);

  // Reset the chosen size when the featured chip changes.
  const lastChip = useRef(featured?.accelerator.id);
  useEffect(() => {
    if (featured && featured.accelerator.id !== lastChip.current) {
      lastChip.current = featured.accelerator.id;
      setConfigId(undefined);
    }
  }, [featured]);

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
    if (kindFilter !== "asic") q.set("kind", kindFilter);
    if (vendorFilter !== "all") q.set("ven", vendorFilter);
    if (mode === "training") {
      q.set("method", method);
      if (method === "lora" || method === "qlora") q.set("r", String(loraRank));
      q.set("opt", optimizer);
      if (checkpointing) q.set("ck", "1");
    } else {
      if (kvDtype !== "default") q.set("kv", kvDtype);
      if (tensorParallel > 0) q.set("tp", String(tensorParallel));
    }
    if (featured) q.set("chip", featured.accelerator.id);
    if (configId) q.set("cfg", configId);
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
    kindFilter,
    vendorFilter,
    method,
    loraRank,
    optimizer,
    checkpointing,
    kvDtype,
    tensorParallel,
    featured,
    configId,
    router,
    pathname,
  ]);

  return (
    <div className="mx-auto grid max-w-6xl gap-6 px-4 py-8 sm:px-6 lg:grid-cols-[360px_1fr]">
      <aside className="space-y-5 lg:sticky lg:top-4 lg:self-start">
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
            method,
            setMethod,
            loraRank,
            setLoraRank,
            optimizer,
            setOptimizer,
            checkpointing,
            setCheckpointing,
            kvDtype,
            setKvDtype,
            tensorParallel,
            setTensorParallel,
          }}
        />
        <CustomHardware
          vram={customVram}
          setVram={setCustomVram}
          chips={customChips}
          setChips={setCustomChips}
          bw={customBw}
          setBw={setCustomBw}
          active={featured?.accelerator.id === "custom"}
          onUse={() => setChipId("custom")}
        />
      </aside>

      <section className="min-w-0 space-y-6">
        {!effectiveModel ? (
          <EmptyState />
        ) : (
          <>
            {featured && featuredResult && (
              <FeaturedVerdict
                accelerator={featured.accelerator}
                result={featuredResult}
                configId={configId}
                setConfigId={setConfigId}
                ladder={ladder}
              />
            )}
            <FitBoard
              items={boardItems}
              total={boardItems.length}
              fitCount={fitCount}
              selectedId={featured?.accelerator.id}
              onSelect={setChipId}
              kindFilter={kindFilter}
              setKindFilter={setKindFilter}
              vendorFilter={vendorFilter}
              setVendorFilter={setVendorFilter}
            />
          </>
        )}
      </section>
    </div>
  );
}

/** Cheapest published per-unit price for a result (Infinity if unpriced), for sorting. */
function cheapest(r: VerdictResult): number {
  const c = r.recommendedConfiguration?.cost ?? r.selectedConfiguration?.cost;
  return c?.amountUSD ?? Number.POSITIVE_INFINITY;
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

// Module-level cache so suggestions survive re-renders and repeat keystrokes.
const searchCache = new Map<string, Suggestion[]>();

function ModelPanel(p: ModelPanelProps) {
  const [suggestions, setSuggestions] = useState<Suggestion[]>([]);
  const [open, setOpen] = useState(false);
  const [searching, setSearching] = useState(false);
  const [active, setActive] = useState(-1);
  const boxRef = useRef<HTMLDivElement>(null);
  // Only search once the user edits the field, so the seeded default id does not
  // pop a dropdown on first paint.
  const touched = useRef(false);

  // Debounced, race-safe typeahead against the Hugging Face Hub.
  useEffect(() => {
    const q = p.modelId.trim();
    if (p.manual || !touched.current || q.length < 2) {
      setSuggestions([]);
      setSearching(false);
      return;
    }
    const cached = searchCache.get(q);
    if (cached) {
      setSuggestions(cached);
      setActive(-1);
      setOpen(true);
      setSearching(false);
      return;
    }
    const ctrl = new AbortController();
    setSearching(true);
    const t = setTimeout(async () => {
      try {
        const res = await fetch(`/api/model-search?q=${encodeURIComponent(q)}&limit=8`, {
          signal: ctrl.signal,
        });
        if (!res.ok) {
          setSuggestions([]);
          return;
        }
        const data = (await res.json()) as Suggestion[];
        const list = Array.isArray(data) ? data : [];
        searchCache.set(q, list);
        setSuggestions(list);
        setActive(-1);
        setOpen(true);
      } catch (e) {
        if ((e as Error).name !== "AbortError") setSuggestions([]);
      } finally {
        setSearching(false);
      }
    }, 120);
    return () => {
      clearTimeout(t);
      ctrl.abort();
    };
  }, [p.modelId, p.manual]);

  useEffect(() => {
    function onClick(e: MouseEvent) {
      if (boxRef.current && !boxRef.current.contains(e.target as Node)) setOpen(false);
    }
    document.addEventListener("mousedown", onClick);
    return () => document.removeEventListener("mousedown", onClick);
  }, []);

  const choose = (id: string) => {
    setOpen(false);
    setActive(-1);
    p.loadModel(id);
  };

  const onKeyDown = (e: React.KeyboardEvent) => {
    if (!open || suggestions.length === 0) {
      if (e.key === "Enter") {
        setOpen(false);
        p.loadModel(p.modelId);
      }
      return;
    }
    if (e.key === "ArrowDown") {
      e.preventDefault();
      setActive((i) => (i + 1) % suggestions.length);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      setActive((i) => (i <= 0 ? suggestions.length - 1 : i - 1));
    } else if (e.key === "Enter") {
      e.preventDefault();
      const pick = suggestions[active] ?? suggestions[0];
      if (pick) choose(pick.id);
      else {
        setOpen(false);
        p.loadModel(p.modelId);
      }
    } else if (e.key === "Escape") {
      setOpen(false);
    }
  };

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
          <div ref={boxRef} className="relative">
            <div className="flex gap-2">
              <input
                value={p.modelId}
                onChange={(e) => {
                  touched.current = true;
                  p.setModelId(e.target.value);
                }}
                onFocus={() => suggestions.length && setOpen(true)}
                onKeyDown={onKeyDown}
                placeholder="search models, e.g. llama 3.1"
                className={fieldClass()}
                aria-label="Hugging Face model id"
                aria-autocomplete="list"
                autoComplete="off"
              />
              <button
                type="button"
                onClick={() => {
                  setOpen(false);
                  p.loadModel(p.modelId);
                }}
                className="rounded-md bg-ink px-3 py-2 text-sm font-500 text-white hover:bg-accent-ink"
              >
                {p.loading ? "…" : "Load"}
              </button>
            </div>
            {open && (suggestions.length > 0 || searching) && (
              <ul className="absolute z-10 mt-1 max-h-72 w-full overflow-auto rounded-md border border-line bg-surface shadow-lg">
                {searching && suggestions.length === 0 && (
                  <li className="px-3 py-2 font-mono text-xs text-muted">searching…</li>
                )}
                {suggestions.map((s, i) => (
                  <li key={s.id}>
                    <button
                      type="button"
                      onMouseEnter={() => setActive(i)}
                      onClick={() => choose(s.id)}
                      className={`flex w-full items-center justify-between gap-2 px-3 py-2 text-left ${i === active ? "bg-paper" : ""}`}
                    >
                      <span className="truncate font-mono text-xs text-ink">{s.id}</span>
                      {s.downloads != null && (
                        <span className="shrink-0 font-mono text-[0.7rem] text-muted">
                          ↓{Intl.NumberFormat("en", { notation: "compact" }).format(s.downloads)}
                        </span>
                      )}
                    </button>
                  </li>
                ))}
              </ul>
            )}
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
              <dd className="text-right text-ink">{p.model.numLayers ?? "n/a"}</dd>
              <dt>context</dt>
              <dd className="text-right text-ink">{p.model.maxContext ?? "n/a"}</dd>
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
  method: TrainingMethod;
  setMethod: (m: TrainingMethod) => void;
  loraRank: number;
  setLoraRank: (n: number) => void;
  optimizer: Optimizer;
  setOptimizer: (o: Optimizer) => void;
  checkpointing: boolean;
  setCheckpointing: (b: boolean) => void;
  kvDtype: KvCacheDtype | "default";
  setKvDtype: (d: KvCacheDtype | "default") => void;
  tensorParallel: number;
  setTensorParallel: (n: number) => void;
}

const CTX_STEPS = [512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072];

function SettingsPanel(p: SettingsProps) {
  const ctxIdx = Math.max(0, CTX_STEPS.indexOf(p.seqLen) === -1 ? 4 : CTX_STEPS.indexOf(p.seqLen));
  const isPeft = p.method === "lora" || p.method === "qlora";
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

      {p.mode === "training" && (
        <div>
          <Label>training method</Label>
          <select
            value={p.method}
            onChange={(e) => p.setMethod(e.target.value as TrainingMethod)}
            className={fieldClass()}
          >
            {METHODS.map((m) => (
              <option key={m} value={m}>
                {m}
              </option>
            ))}
          </select>
          {isPeft && (
            <div className="mt-3">
              <Label>LoRA rank · {p.loraRank}</Label>
              <input
                type="range"
                min={4}
                max={128}
                step={4}
                value={p.loraRank}
                onChange={(e) => p.setLoraRank(Number(e.target.value))}
                className="w-full accent-accent"
                aria-label="LoRA rank"
              />
            </div>
          )}
        </div>
      )}

      <div>
        <Label>
          {p.mode === "training" ? "base weight precision" : "weight precision (quantization)"}
        </Label>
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

      {p.mode === "inference" && (
        <>
          <div>
            <Label>KV-cache precision</Label>
            <select
              value={p.kvDtype}
              onChange={(e) => p.setKvDtype(e.target.value as KvCacheDtype | "default")}
              className={fieldClass()}
            >
              <option value="default">match model</option>
              {KV_DTYPES.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
            </select>
          </div>
          <div>
            <Label>tensor-parallel degree</Label>
            <select
              value={p.tensorParallel}
              onChange={(e) => p.setTensorParallel(Number(e.target.value))}
              className={fieldClass()}
            >
              {TP_OPTIONS.map((t) => (
                <option key={t} value={t}>
                  {t === 0 ? "auto (min chips)" : `${t}-way`}
                </option>
              ))}
            </select>
          </div>
        </>
      )}

      <div>
        <Label>context length · {p.seqLen.toLocaleString()}</Label>
        <input
          type="range"
          min={0}
          max={CTX_STEPS.length - 1}
          value={ctxIdx}
          onChange={(e) => p.setSeqLen(CTX_STEPS[Number(e.target.value)] ?? 8192)}
          className="w-full accent-accent"
          aria-label="context length"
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
          aria-label="batch size"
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
          <HyperparamHints method={p.method} />
        </>
      )}
    </div>
  );
}

function HyperparamHints({ method }: { method: TrainingMethod }) {
  const info = trainingMethods.find((m) => m.method === method);
  if (!info) return null;
  return (
    <div className="rule pt-3">
      <div className="eyebrow mb-1">suggested hyperparameters</div>
      <p className="mb-2 text-xs leading-relaxed text-muted">{info.summary}</p>
      <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5 font-mono text-xs">
        {info.hyperparameters.map((h) => (
          <div key={h.name} className="contents">
            <dt className="text-muted">{h.name}</dt>
            <dd className="text-right text-ink">{h.value}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-2 text-xs text-muted">
        Defaults from{" "}
        {info.sources.map((s, i) => (
          <span key={s.url}>
            {i > 0 && ", "}
            <a
              href={s.url}
              target="_blank"
              rel="noreferrer"
              className="text-accent hover:underline"
            >
              {s.publisher}
            </a>
          </span>
        ))}
        .
      </p>
    </div>
  );
}

function CustomHardware(p: {
  vram: string;
  setVram: (v: string) => void;
  chips: string;
  setChips: (v: string) => void;
  bw: string;
  setBw: (v: string) => void;
  active: boolean;
  onUse: () => void;
}) {
  const valid = Number(p.vram) > 0;
  return (
    <div className="card space-y-3 p-4">
      <div className="flex items-center justify-between">
        <h2 className="font-mono text-sm font-600">Custom hardware</h2>
        {p.active && <span className="font-mono text-xs text-runs">in use</span>}
      </div>
      <p className="text-xs text-muted">
        Size your model against a device we don&apos;t list. These are your numbers, not our cited
        data.
      </p>
      <div className="grid grid-cols-2 gap-3">
        <div>
          <Label>vram / device (GiB)</Label>
          <input
            value={p.vram}
            onChange={(e) => p.setVram(e.target.value)}
            inputMode="decimal"
            placeholder="e.g. 24"
            className={fieldClass()}
            aria-label="custom VRAM per device in GiB"
          />
        </div>
        <div>
          <Label>devices</Label>
          <input
            value={p.chips}
            onChange={(e) => p.setChips(e.target.value)}
            inputMode="numeric"
            className={fieldClass()}
            aria-label="custom device count"
          />
        </div>
        <div className="col-span-2">
          <Label>bandwidth GB/s (optional)</Label>
          <input
            value={p.bw}
            onChange={(e) => p.setBw(e.target.value)}
            inputMode="decimal"
            placeholder="enables a tok/s estimate"
            className={fieldClass()}
            aria-label="custom memory bandwidth in GB per second"
          />
        </div>
      </div>
      <button
        type="button"
        onClick={p.onUse}
        disabled={!valid}
        className="w-full rounded-md bg-ink px-3 py-2 text-sm font-500 text-white transition-colors hover:bg-accent-ink disabled:opacity-40"
      >
        Check this hardware
      </button>
    </div>
  );
}

/* ----------------------------- output ----------------------------- */

function EmptyState() {
  return (
    <div className="card grid min-h-[300px] place-items-center p-8 text-center">
      <div>
        <p className="font-mono text-sm text-muted">No model loaded.</p>
        <p className="mt-2 max-w-sm text-sm text-muted">
          Search a Hugging Face model (e.g.{" "}
          <span className="font-mono">meta-llama/Llama-3.1-8B</span>) or switch to manual entry to
          size any model.
        </p>
      </div>
    </div>
  );
}

/** Headline per-unit price, e.g. "$2/chip-hr (google-cloud, est.)". */
function formatCost(cost?: ConfigCost): string {
  if (!cost) return "price not listed";
  if (cost.amountUSD == null) return cost.note ?? "price not listed";
  const flags = [cost.provider, cost.isMarketEstimate ? "est." : undefined]
    .filter(Boolean)
    .join(", ");
  return `$${cost.amountUSD}/${cost.per ?? "hr"}${flags ? ` (${flags})` : ""}`;
}

/** Per-unit price, plus the whole-size total when priced per chip/GPU. */
function costWithTotal(cost: ConfigCost | undefined, chips: number): string {
  if (!cost || cost.amountUSD == null) return cost?.note ?? "price not listed";
  const per = cost.per ?? "hr";
  const head = formatCost(cost);
  if (/(chip|gpu)-/.test(per) && Number.isFinite(chips) && chips > 1) {
    const total = Math.round(cost.amountUSD * chips * 100) / 100;
    return `${head} · ~$${total}/hr total`;
  }
  return head;
}

function pctLabel(frac: number): string {
  return Number.isFinite(frac) ? `${Math.round(frac * 100)}%` : "overflow";
}

/** Compact tokens/sec, e.g. "1.2k" or "340". */
function fmtRate(tokPerSec: number): string {
  if (!Number.isFinite(tokPerSec) || tokPerSec <= 0) return "n/a";
  return tokPerSec >= 1000
    ? `${(tokPerSec / 1000).toFixed(tokPerSec >= 10000 ? 0 : 1)}k`
    : String(Math.round(tokPerSec));
}

/** Time-to-first-token as ms or s. */
function fmtTtft(seconds: number): string {
  return seconds < 1 ? `${Math.round(seconds * 1000)} ms` : `${seconds.toFixed(1)} s`;
}

function FeaturedVerdict({
  accelerator: a,
  result: r,
  configId,
  setConfigId,
  ladder,
}: {
  accelerator: Accelerator;
  result: VerdictResult;
  configId?: string;
  setConfigId: (id: string | undefined) => void;
  ladder: LadderRow[];
}) {
  const style = VERDICT_STYLE[r.verdict];
  const cap = a.memory.capacityGiB.value * GIB;
  const rows = memoryRows(r);
  const selected = r.selectedConfiguration ?? r.recommendedConfiguration;
  const selectedConfig = a.configurations?.find((c) => c.id === selected?.id);
  const usable = r.sharding.usableBytesPerChip;
  const effPerChip = Number.isFinite(r.occupancyFraction)
    ? r.occupancyFraction * usable
    : Number.POSITIVE_INFINITY;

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
            {VENDOR_LABEL[a.vendor] ?? a.vendor} · {r.mode}
          </div>
        </div>
      </div>

      <div className="space-y-5 px-5 py-5">
        <OccupancyMeter
          perChipBytes={effPerChip}
          usableBytes={usable}
          capacityBytes={cap}
          verdict={r.verdict}
          chipsNeeded={r.effectiveChips}
        />

        <div className="flex flex-wrap gap-x-8 gap-y-2">
          <Stat
            label="chips needed"
            value={Number.isFinite(r.chipsNeeded) ? String(r.chipsNeeded) : "n/a"}
          />
          <Stat label="occupancy / chip" value={pctLabel(r.occupancyFraction)} />
          <Stat label="total memory" value={formatBytes(r.memory.totalBytes)} />
          {r.safeContext != null && (
            <Stat label="safe context" value={`~${r.safeContext.toLocaleString()} tok`} />
          )}
          {r.throughput && r.throughput.decodeTokensPerSec > 0 && (
            <Stat
              label={`decode · ${r.throughput.bound}-bound`}
              value={`~${fmtRate(r.throughput.decodeTokensPerSec)} tok/s`}
            />
          )}
          {r.throughput?.ttftSeconds != null && r.throughput.ttftSeconds > 0 && (
            <Stat label="time to first token" value={`~${fmtTtft(r.throughput.ttftSeconds)}`} />
          )}
        </div>
        {r.throughput && r.throughput.decodeTokensPerSec > 0 && (
          <p className="-mt-2 font-mono text-xs text-faint">
            Throughput is a first-order ceiling from published bandwidth and compute, single stream.
            Real serving is lower.
          </p>
        )}

        {r.verdict === "UNSUPPORTED" && r.nativeAlternative && (
          <div className="rounded-md border border-unsupported bg-unsupported-soft px-3 py-2 text-sm">
            <span className="font-600 text-unsupported">Native path:</span>{" "}
            <span className="text-ink">{r.nativeAlternative}</span>
          </div>
        )}

        {/* Size ladder: every rentable size, with its own occupancy, fit, and cost. */}
        {ladder.length ? (
          <div className="rounded-md border border-line">
            <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line px-3 py-2">
              <span className="eyebrow">size ladder</span>
              <span className="font-mono text-xs text-muted">
                {ladder.filter((l) => l.fits).length} of {ladder.length} sizes fit
              </span>
            </div>
            <ul className="max-h-60 divide-y divide-line overflow-auto">
              {ladder.map((row) => {
                const isSel = row.id === selected?.id;
                return (
                  <li key={row.id}>
                    <button
                      type="button"
                      onClick={() => setConfigId(row.id)}
                      aria-pressed={isSel}
                      className={`flex w-full items-center gap-3 px-3 py-1.5 text-left font-mono text-xs transition-colors hover:bg-paper ${isSel ? "bg-paper" : ""}`}
                    >
                      <span className="min-w-0 flex-1 truncate text-ink">{row.name}</span>
                      <span
                        className={`w-20 shrink-0 text-right ${row.fits ? "text-runs" : "text-wontfit"}`}
                      >
                        {row.fits ? pctLabel(row.occupancy) : "too small"}
                      </span>
                      <span className="w-16 shrink-0 text-right text-muted">
                        {row.cost?.amountUSD != null ? `$${row.cost.amountUSD}` : "n/a"}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
            <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1 border-t border-line px-3 py-2 font-mono text-xs text-muted">
              {selectedConfig?.host?.machineType && (
                <>
                  <dt>machine</dt>
                  <dd className="text-right text-ink">{selectedConfig.host.machineType}</dd>
                </>
              )}
              {selectedConfig?.host?.processor && (
                <>
                  <dt>processor</dt>
                  <dd className="text-right text-ink">{selectedConfig.host.processor}</dd>
                </>
              )}
              {selectedConfig?.host?.vcpus && (
                <>
                  <dt>host cpu / ram</dt>
                  <dd className="text-right text-ink">
                    {selectedConfig.host.vcpus.value} vCPU
                    {selectedConfig.host.ramGiB ? ` · ${selectedConfig.host.ramGiB.value} GB` : ""}
                  </dd>
                </>
              )}
              {selectedConfig?.host?.nicGbps && (
                <>
                  <dt>network</dt>
                  <dd className="text-right text-ink">{selectedConfig.host.nicGbps.value} Gbps</dd>
                </>
              )}
              <dt>cost</dt>
              <dd className="text-right text-ink">
                {costWithTotal(selected?.cost, selected?.chips ?? Number.NaN)}
              </dd>
            </dl>
          </div>
        ) : null}

        <MemoryBar rows={rows} total={r.memory.totalBytes} />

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
          {a.id === "custom" ? (
            <p className="text-xs text-muted">
              These specs are the values you entered, not from our cited dataset.
            </p>
          ) : (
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
                  <span className="text-muted"> · {c.publisher}</span>
                </li>
              ))}
            </ul>
          )}
          <p className="mt-3 font-mono text-xs text-muted">
            Estimate · {r.assumptions.method ? `${r.assumptions.method} · ` : ""}batch{" "}
            {r.assumptions.batchSize} · ctx {r.assumptions.seqLen.toLocaleString()} ·{" "}
            {Math.round(r.assumptions.usableFraction * 100)}% usable
            {r.assumptions.optimizer ? ` · ${r.assumptions.optimizer}` : ""}
            {r.assumptions.kvDtype ? ` · kv ${r.assumptions.kvDtype}` : ""}
            {r.assumptions.tensorParallel ? ` · tp ${r.assumptions.tensorParallel}` : ""}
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

/** Small inline occupancy bar for a board row. */
function MiniMeter({ frac, verdict }: { frac: number; verdict: Verdict }) {
  const pct = Number.isFinite(frac) ? Math.min(100, Math.max(3, frac * 100)) : 100;
  return (
    <span
      className="relative inline-block h-2 w-14 overflow-hidden rounded-full bg-line align-middle"
      aria-hidden
    >
      <span className={`block h-full ${VERDICT_STYLE[verdict].dot}`} style={{ width: `${pct}%` }} />
    </span>
  );
}

const KIND_TABS: { key: KindFilter; label: string }[] = [
  { key: "all", label: "All" },
  { key: "asic", label: "ASICs" },
  { key: "gpu", label: "GPUs" },
];

function FitBoard({
  items,
  total,
  fitCount,
  selectedId,
  onSelect,
  kindFilter,
  setKindFilter,
  vendorFilter,
  setVendorFilter,
}: {
  items: Evaluated[];
  total: number;
  fitCount: number;
  selectedId?: string;
  onSelect: (id: string) => void;
  kindFilter: KindFilter;
  setKindFilter: (k: KindFilter) => void;
  vendorFilter: string;
  setVendorFilter: (v: string) => void;
}) {
  return (
    <div className="card overflow-hidden">
      {/* Prominent filter bar: the controls that decide what's compared. */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-line px-5 py-3">
        <div>
          <h3 className="font-mono text-sm font-600">Will it fit?</h3>
          <p className="text-xs text-muted">
            {fitCount} of {total} accelerators fit · sorted by best fit, then price
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <div className="flex rounded-md border border-line p-0.5 text-xs">
            {KIND_TABS.map((t) => (
              <button
                key={t.key}
                type="button"
                onClick={() => setKindFilter(t.key)}
                aria-pressed={kindFilter === t.key}
                className={`rounded px-2.5 py-1 font-500 ${kindFilter === t.key ? "bg-accent text-white" : "text-muted hover:text-ink"}`}
              >
                {t.label}
              </button>
            ))}
          </div>
          <select
            value={vendorFilter}
            onChange={(e) => setVendorFilter(e.target.value)}
            className="rounded-md border border-line bg-paper px-2 py-1 font-mono text-xs text-ink outline-none focus:border-accent"
            aria-label="filter by vendor"
          >
            <option value="all">all vendors</option>
            <option value="google">Google TPU</option>
            <option value="aws">AWS</option>
            <option value="intel">Intel Gaudi</option>
            <option value="nvidia">NVIDIA</option>
          </select>
        </div>
      </div>

      {items.length === 0 ? (
        <p className="px-5 py-8 text-center text-sm text-muted">
          No accelerators match this filter.
        </p>
      ) : (
        <ul className="divide-y divide-line">
          {items.map(({ accelerator: a, result: r }) => {
            const style = VERDICT_STYLE[r.verdict];
            const isSel = a.id === selectedId;
            const size = r.recommendedConfiguration;
            return (
              <li key={a.id}>
                <button
                  type="button"
                  onClick={() => onSelect(a.id)}
                  aria-pressed={isSel}
                  className={`w-full px-4 py-3 text-left transition-colors hover:bg-paper sm:px-5 ${isSel ? "bg-paper" : ""}`}
                >
                  <div className="flex items-center gap-3">
                    <span
                      aria-hidden
                      className={`h-2.5 w-2.5 shrink-0 rounded-full ${style.dot}`}
                    />
                    <span className="min-w-0 flex-1 truncate font-mono text-sm text-ink">
                      {a.chipName.value}
                    </span>
                    <span className={`shrink-0 font-mono text-xs font-700 ${style.text}`}>
                      {style.label}
                    </span>
                  </div>
                  <div className="mt-2 flex flex-wrap items-center gap-x-4 gap-y-1 pl-[1.375rem] font-mono text-xs text-muted">
                    <span className="inline-flex items-center gap-1.5">
                      <MiniMeter frac={r.occupancyFraction} verdict={r.verdict} />
                      {pctLabel(r.occupancyFraction)}
                    </span>
                    <span>
                      {Number.isFinite(r.chipsNeeded) ? `${r.chipsNeeded}×` : "n/a"} ·{" "}
                      {formatBytes(a.memory.capacityGiB.value * GIB)}/chip
                    </span>
                    {size && <span className="text-ink/80">{size.name}</span>}
                    <span>{size ? formatCost(size.cost) : "n/a"}</span>
                    <span className="text-muted">{VENDOR_LABEL[a.vendor] ?? a.vendor}</span>
                  </div>
                </button>
              </li>
            );
          })}
        </ul>
      )}
    </div>
  );
}

/** Segment colors, grouped by meaning: model weights (indigo), extra training
 *  state (amber/violet), the live workload (teal), and slack (slate). */
const SEG_COLOR: Record<string, string> = {
  weights: "#3a3fc4",
  "frozen base": "#9698e0",
  "adapter weights": "#3a3fc4",
  gradients: "#b45309",
  "adapter gradients": "#b45309",
  optimizer: "#7c3aed",
  "adapter optimizer": "#7c3aed",
  "kv cache": "#0e7f88",
  activations: "#12a594",
  overhead: "#9aa4b2",
};

/** Stacked bar of the memory breakdown with a labelled legend, the way VRAM
 *  calculators show where the memory goes. */
function MemoryBar({ rows, total }: { rows: [string, number][]; total: number }) {
  const segs = rows.filter(([label]) => label !== "total").filter(([, bytes]) => bytes > 0);
  const denom = total > 0 ? total : 1;
  return (
    <div>
      <div className="mb-2 flex items-baseline justify-between">
        <span className="eyebrow">where the memory goes</span>
        <span className="font-mono text-sm font-600 text-ink">{formatBytes(total)}</span>
      </div>
      <div
        className="flex h-4 w-full gap-px overflow-hidden rounded-md border border-line bg-paper"
        role="img"
        aria-label={`Memory breakdown totalling ${formatBytes(total)}`}
      >
        {segs.map(([label, bytes]) => (
          <span
            key={label}
            title={`${label}: ${formatBytes(bytes)}`}
            style={{ width: `${(bytes / denom) * 100}%`, backgroundColor: SEG_COLOR[label] }}
            className="h-full"
          />
        ))}
      </div>
      <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-1.5 sm:grid-cols-3">
        {segs.map(([label, bytes]) => (
          <div key={label} className="flex items-center gap-2">
            <span
              aria-hidden
              className="h-2.5 w-2.5 shrink-0 rounded-[3px]"
              style={{ backgroundColor: SEG_COLOR[label] }}
            />
            <dt className="min-w-0 flex-1 truncate text-xs text-muted">{label}</dt>
            <dd className="font-mono text-xs text-ink">{formatBytes(bytes)}</dd>
          </div>
        ))}
      </dl>
    </div>
  );
}

function memoryRows(r: VerdictResult): [string, number][] {
  const b = r.memory.breakdown;
  if ("modelStates" in b) {
    if (b.frozenWeights > 0) {
      return [
        ["frozen base", b.frozenWeights],
        ["adapter weights", b.weights],
        ["adapter gradients", b.gradients],
        ["adapter optimizer", b.optimizerStates],
        ["activations", b.activations],
        ["overhead", b.overhead],
        ["total", b.total],
      ];
    }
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
