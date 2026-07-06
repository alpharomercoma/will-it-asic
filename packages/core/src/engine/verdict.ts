import type { Accelerator, Citation, SupportNote } from "../schema";
import type { ModelSpec } from "../schema/model-spec";
import type {
  KvCacheDtype,
  ShardingStrategy,
  TechniqueSupportNote,
  TrainingMethod,
} from "../schema/technique";
import { type CompatibilityResult, type Mode, resolveCompatibility } from "./compatibility";
import {
  type ConfigCost,
  cheapestCost,
  configurationById,
  pickConfiguration,
  safeContextTokens,
} from "./configuration";
import { type ByteDType } from "./dtype";
import {
  DEFAULT_FRAMEWORK_OVERHEAD,
  type InferenceBreakdown,
  inferenceMemory,
} from "./memory/inference";
import { type Optimizer, type TrainingBreakdown, trainingMemory } from "./memory/training";
import { DEFAULT_USABLE_FRACTION, type ShardingResult, solveSharding } from "./sharding";
import { type TechniqueSupportResult, resolveTechniqueSupport } from "./technique-support";
import { type ThroughputEstimate, estimateThroughput } from "./throughput";

export type Verdict = "RUNS" | "TIGHT" | "WONT_FIT" | "UNSUPPORTED" | "UNKNOWN";

export const DEFAULT_SEQ_LEN = 8192;
export const DEFAULT_TIGHT_HEADROOM = 0.1;

export interface EvaluateInput {
  model: ModelSpec;
  accelerator: Accelerator;
  mode: Mode;
  batchSize?: number;
  seqLen?: number;
  usableFraction?: number;
  frameworkOverhead?: number;
  // training-only knobs
  method?: TrainingMethod;
  optimizer?: Optimizer;
  loraRank?: number;
  activationCheckpointing?: boolean;
  activationFactor?: number;
  shardingStrategy?: ShardingStrategy;
  // inference-only knobs
  kvDtype?: KvCacheDtype;
  /** Pinned tensor-parallel degree (chips used per replica). */
  tensorParallel?: number;
  // configuration / cost
  configurationId?: string;
  // data + thresholds
  supportNotes?: SupportNote[];
  techniqueSupportNotes?: TechniqueSupportNote[];
  tightHeadroomFraction?: number;
}

export interface VerdictAssumptions {
  mode: Mode;
  batchSize: number;
  seqLen: number;
  usableFraction: number;
  method?: TrainingMethod;
  optimizer?: Optimizer;
  loraRank?: number;
  shardingStrategy?: ShardingStrategy;
  activationCheckpointing?: boolean;
  kvDtype?: KvCacheDtype;
  tensorParallel?: number;
  weightDtype: ByteDType;
}

export interface ConfigurationOutcome {
  id: string;
  name: string;
  chips: number;
  fits: boolean;
  /** Per-chip memory occupancy at this configuration's chip count (1.0 = full, >1 = overflow). */
  occupancyFraction: number;
  /** Largest context (tokens) that still fits at this size, inference only. */
  safeContext?: number;
  cost?: ConfigCost;
}

export interface VerdictResult {
  verdict: Verdict;
  acceleratorId: string;
  mode: Mode;
  memory: {
    totalBytes: number;
    breakdown: InferenceBreakdown | TrainingBreakdown;
  };
  sharding: ShardingResult;
  /** Minimum chips required to fit the workload. */
  chipsNeeded: number;
  /** Chip count the headline verdict reflects (selected size if chosen, else chipsNeeded). */
  effectiveChips: number;
  /** Per-chip occupancy the headline verdict reflects (1.0 = full, >1 = overflow). */
  occupancyFraction: number;
  compatibility: CompatibilityResult;
  techniqueSupport: TechniqueSupportResult;
  nativeAlternative?: string;
  /** Smallest configuration that fits (or the largest if none does). */
  recommendedConfiguration?: ConfigurationOutcome;
  /** The configuration the user explicitly selected, if any. */
  selectedConfiguration?: ConfigurationOutcome;
  /** Largest context (tokens) that still fits at chipsNeeded, inference only. */
  safeContext?: number;
  /** First-order serving throughput (tok/s + TTFT) at the headline size, inference only. */
  throughput?: ThroughputEstimate;
  reasons: string[];
  citations: Citation[];
  assumptions: VerdictAssumptions;
}

type SupportLevel = "ok" | "issues" | "unknown" | "unsupported";

function curatedToLevel(compat: CompatibilityResult): SupportLevel {
  const curated = compat.curated;
  if (curated) {
    if (curated.status === "known-good") return "ok";
    if (curated.status === "known-issues") return "issues";
    if (curated.status === "unsupported") return "unsupported";
    // "untested" falls back to the compiler heuristic.
  }
  switch (compat.compilerSupport) {
    case "supported":
    case "likely":
      return "ok";
    case "unsupported":
      return "unsupported";
    default:
      return "unknown";
  }
}

function dedupeCitations(citations: Citation[]): Citation[] {
  const seen = new Set<string>();
  const out: Citation[] = [];
  for (const c of citations) {
    if (seen.has(c.url)) continue;
    seen.add(c.url);
    out.push(c);
  }
  return out;
}

/** Technique slugs to check support for, given the request. */
function techniquesFor(
  mode: Mode,
  model: ModelSpec,
  method: TrainingMethod | undefined,
  kvDtype: KvCacheDtype | undefined,
): string[] {
  if (mode === "training") return method ? [method] : [];
  const slugs: string[] = [model.dtype];
  if (kvDtype === "fp8" || kvDtype === "int8") slugs.push(`kv-${kvDtype}`);
  return slugs;
}

/**
 * The heart of will-it-asic: combine memory fit, multi-chip sharding, compiler /
 * curated compatibility, and per-technique support into a single cited verdict
 * with a full breakdown plus the cheapest configuration that fits. Pure.
 */
export function evaluate(input: EvaluateInput): VerdictResult {
  const { model, accelerator, mode } = input;
  const batchSize = input.batchSize ?? 1;
  const seqLen = input.seqLen ?? Math.min(model.maxContext ?? DEFAULT_SEQ_LEN, DEFAULT_SEQ_LEN);
  const usableFraction = input.usableFraction ?? DEFAULT_USABLE_FRACTION;
  const tight = input.tightHeadroomFraction ?? DEFAULT_TIGHT_HEADROOM;
  const overheadFraction = input.frameworkOverhead ?? DEFAULT_FRAMEWORK_OVERHEAD;

  // --- Memory + sharding ---
  let breakdown: InferenceBreakdown | TrainingBreakdown;
  let shardableBytes: number;
  let replicatedBytes: number;
  let method: TrainingMethod | undefined;
  let optimizer: Optimizer | undefined;
  let shardingStrategy: ShardingStrategy | undefined;
  let minChips: number | undefined;

  if (mode === "inference") {
    const inf = inferenceMemory({
      model,
      batchSize,
      seqLen,
      frameworkOverhead: overheadFraction,
      kvDtype: input.kvDtype,
    });
    breakdown = inf;
    // Weights + KV shard across tensor/pipeline-parallel chips.
    shardableBytes = inf.total;
    replicatedBytes = 0;
    minChips = input.tensorParallel;
  } else {
    method = input.method ?? "full-finetune";
    optimizer = input.optimizer ?? "adamw";
    shardingStrategy = input.shardingStrategy ?? "zero3";
    const train = trainingMemory({
      model,
      method,
      optimizer,
      loraRank: input.loraRank,
      batchSize,
      seqLen,
      activationCheckpointing: input.activationCheckpointing,
      activationFactor: input.activationFactor,
      frameworkOverhead: input.frameworkOverhead,
    });
    breakdown = train;
    if (shardingStrategy === "none") {
      shardableBytes = 0;
      replicatedBytes = train.total;
    } else {
      // ZeRO-3 / FSDP shard the model states; activations stay per chip. Overhead
      // is split proportionally so the parts still sum to the displayed total.
      const base = train.modelStates + train.activations;
      const overheadOnModel = base > 0 ? train.overhead * (train.modelStates / base) : 0;
      shardableBytes = train.modelStates + overheadOnModel;
      replicatedBytes = train.activations + (train.overhead - overheadOnModel);
    }
  }

  const maxChips =
    accelerator.scale.maxChipsPerSystem?.value ?? accelerator.scale.chipsPerScaleUnit.value;
  const sharding = solveSharding({
    shardableBytes,
    replicatedBytes,
    capacityGiB: accelerator.memory.capacityGiB.value,
    usableFraction,
    maxChips,
    minChips,
  });

  // Per-chip occupancy if the shardable bytes were spread across `chips` chips.
  // The replicated portion sits on every chip; the shardable portion divides.
  const usableBytesPerChip = sharding.usableBytesPerChip;
  const occupancyAt = (chips: number): number => {
    if (!Number.isFinite(chips) || chips <= 0 || usableBytesPerChip <= 0) {
      return Number.POSITIVE_INFINITY;
    }
    return (replicatedBytes + shardableBytes / chips) / usableBytesPerChip;
  };
  // Largest context (tokens) that still fits at `chips` chips (inference only).
  const kvBytesPerToken = "kvCache" in breakdown && seqLen > 0 ? breakdown.kvCache / seqLen : 0;
  const safeCtxAt = (chips: number): number | undefined => {
    if (mode !== "inference" || !("kvCache" in breakdown)) return undefined;
    return safeContextTokens({
      weightsBytes: breakdown.weights,
      kvBytesPerToken,
      overheadFraction,
      usableBytesPerChip,
      chips,
      maxContext: model.maxContext,
    });
  };

  // The size the headline verdict is judged against:
  //   • an explicitly chosen configuration, else
  //   • the raw chips-needed minimum (the honest "how many chips this takes").
  // The smallest rentable configuration that fits is still computed below and
  // surfaced as `recommendedConfiguration`, but it no longer silently overrides
  // the headline, so "chips needed" reads the same on every surface.
  const finiteNeed = Number.isFinite(sharding.chipsNeeded);
  const selectedConfig = input.configurationId
    ? configurationById(accelerator, input.configurationId)
    : undefined;
  const picked = finiteNeed ? pickConfiguration(accelerator, sharding.chipsNeeded) : undefined;
  const sizeConfig = selectedConfig;

  const effectiveChips = sizeConfig ? sizeConfig.chips.value : sharding.chipsNeeded;
  const scenarioFits = sizeConfig
    ? finiteNeed &&
      sizeConfig.chips.value >= sharding.chipsNeeded &&
      sizeConfig.chips.value <= maxChips
    : sharding.fits;
  const scenarioHeadroom = sizeConfig
    ? 1 - occupancyAt(sizeConfig.chips.value)
    : sharding.headroomFraction;

  // --- Compatibility (model architecture) + technique support ---
  const compatibility = resolveCompatibility({
    model,
    accelerator,
    mode,
    supportNotes: input.supportNotes,
  });
  const techniqueSupport = resolveTechniqueSupport({
    techniques: techniquesFor(mode, model, method, input.kvDtype),
    accelerator,
    mode,
    notes: input.techniqueSupportNotes,
  });

  // --- Combine into a verdict (deterministic precedence) ---
  const reasons: string[] = [];
  let level = curatedToLevel(compatibility);

  // Workload mismatch (e.g. training on an inference-only chip) is unsupported.
  if (!accelerator.workloads.includes(mode)) {
    level = "unsupported";
    reasons.push(`${accelerator.family} ${accelerator.generation} does not support ${mode}.`);
  }
  // A technique the vendor stack cannot run (e.g. bitsandbytes QLoRA on TPU) is unsupported.
  if (techniqueSupport.status === "unsupported") {
    level = "unsupported";
  } else if (techniqueSupport.status === "issues" && level === "ok") {
    level = "issues";
  }

  let verdict: Verdict;
  if (level === "unsupported") {
    verdict = "UNSUPPORTED";
    if (techniqueSupport.status === "unsupported" && techniqueSupport.nativeAlternative) {
      reasons.push(`Use the chip's native path instead: ${techniqueSupport.nativeAlternative}.`);
    }
  } else if (!scenarioFits) {
    verdict = "WONT_FIT";
    if (!finiteNeed) {
      reasons.push(
        "The per-chip portion (activations + overhead) alone exceeds one chip's usable memory. Try activation checkpointing, a smaller batch, or a shorter context.",
      );
    } else if (selectedConfig) {
      const n = selectedConfig.chips.value;
      reasons.push(
        `The selected size has ${n} chip${n === 1 ? "" : "s"}, but this workload needs ${sharding.chipsNeeded}.`,
      );
    } else {
      reasons.push(
        `Needs ${sharding.chipsNeeded} chips, but only ${maxChips} can be ganged together for one job.`,
      );
    }
  } else if (level === "unknown") {
    verdict = "UNKNOWN";
    reasons.push("Fits in memory, but compiler support for this model is unconfirmed.");
  } else if (level === "issues") {
    verdict = "TIGHT";
  } else if (scenarioHeadroom < tight) {
    verdict = "TIGHT";
    reasons.push(
      `Only ${(scenarioHeadroom * 100).toFixed(0)}% memory headroom per chip${
        sizeConfig ? ` at ${sizeConfig.chips.value} chips` : ""
      }.`,
    );
  } else {
    verdict = "RUNS";
    reasons.push(
      effectiveChips === 1 ? "Fits on a single chip." : `Fits across ${effectiveChips} chips.`,
    );
  }

  reasons.push(...compatibility.reasons);
  reasons.push(...techniqueSupport.reasons);

  // --- Configuration + cost (each outcome carries occupancy + safe-context at its size) ---
  let recommendedConfiguration: ConfigurationOutcome | undefined;
  let selectedConfiguration: ConfigurationOutcome | undefined;
  if (picked) {
    recommendedConfiguration = {
      id: picked.configuration.id,
      name: picked.configuration.name,
      chips: picked.chips,
      fits: picked.fits,
      occupancyFraction: occupancyAt(picked.chips),
      safeContext: safeCtxAt(picked.chips),
      cost: picked.cost,
    };
  }
  if (selectedConfig) {
    const chips = selectedConfig.chips.value;
    selectedConfiguration = {
      id: selectedConfig.id,
      name: selectedConfig.name,
      chips,
      fits: finiteNeed && chips >= sharding.chipsNeeded && chips <= maxChips,
      occupancyFraction: occupancyAt(chips),
      safeContext: safeCtxAt(chips),
      cost: cheapestCost(selectedConfig.pricing),
    };
  }

  // --- Safe context + occupancy the headline reflects (at the effective chip count) ---
  const headlineChips = Number.isFinite(effectiveChips) ? effectiveChips : 1;
  const safeContext = safeCtxAt(headlineChips);
  const occupancyFraction = occupancyAt(headlineChips);

  // --- Serving throughput (inference only), derived from cited bandwidth + compute ---
  // Decode is memory-bandwidth bound; MoE models stream only their active params.
  let throughput: ThroughputEstimate | undefined;
  if (mode === "inference" && "kvCache" in breakdown) {
    const bwPerChip = accelerator.memory.bandwidthGBs?.value;
    if (bwPerChip && bwPerChip > 0 && Number.isFinite(headlineChips)) {
      const bytesPerWeight = model.paramsB > 0 ? breakdown.weights / (model.paramsB * 1e9) : 2;
      const activeParams = (model.activeParamsB ?? model.paramsB) * 1e9;
      // Peak compute at the served dtype where the chip publishes it, else bf16.
      const computeByDtype: Partial<Record<string, number | undefined>> = {
        fp8: accelerator.compute.fp8?.dense,
        int8: accelerator.compute.int8?.dense,
        fp16: accelerator.compute.fp16?.dense,
        bf16: accelerator.compute.bf16?.dense,
      };
      const dtypeCompute = computeByDtype[model.dtype] ?? accelerator.compute.bf16?.dense;
      throughput = estimateThroughput({
        activeParams,
        bytesPerWeight,
        kvCacheBytes: breakdown.kvCache,
        bandwidthBytesPerSec: bwPerChip * 1e9 * headlineChips,
        computeFlopsPerSec: dtypeCompute ? dtypeCompute * 1e12 * headlineChips : undefined,
        promptTokens: seqLen,
      });
    }
  }

  const citations = dedupeCitations([
    accelerator.memory.capacityGiB.source,
    ...compatibility.citations,
    ...techniqueSupport.citations,
  ]);

  const weightDtype: ByteDType = model.dtype;

  return {
    verdict,
    acceleratorId: accelerator.id,
    mode,
    memory: { totalBytes: breakdown.total, breakdown },
    sharding,
    chipsNeeded: sharding.chipsNeeded,
    effectiveChips,
    occupancyFraction,
    compatibility,
    techniqueSupport,
    nativeAlternative: techniqueSupport.nativeAlternative,
    recommendedConfiguration,
    selectedConfiguration,
    safeContext,
    throughput,
    reasons,
    citations,
    assumptions: {
      mode,
      batchSize,
      seqLen,
      usableFraction,
      method,
      optimizer,
      loraRank: method === "lora" || method === "qlora" ? (input.loraRank ?? 16) : undefined,
      shardingStrategy,
      activationCheckpointing: input.activationCheckpointing,
      kvDtype: input.kvDtype,
      tensorParallel: input.tensorParallel,
      weightDtype,
    },
  };
}
