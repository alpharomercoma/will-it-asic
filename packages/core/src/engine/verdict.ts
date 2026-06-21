import type { Accelerator, Citation, SupportNote } from "../schema";
import type { ModelSpec } from "../schema/model-spec";
import { type CompatibilityResult, type Mode, resolveCompatibility } from "./compatibility";
import {
  DEFAULT_FRAMEWORK_OVERHEAD,
  type InferenceBreakdown,
  inferenceMemory,
} from "./memory/inference";
import { type Optimizer, type TrainingBreakdown, trainingMemory } from "./memory/training";
import { DEFAULT_USABLE_FRACTION, type ShardingResult, solveSharding } from "./sharding";

export type Verdict = "RUNS" | "TIGHT" | "WONT_FIT" | "UNSUPPORTED" | "UNKNOWN";
export type ShardingStrategy = "none" | "zero3" | "fsdp";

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
  optimizer?: Optimizer;
  activationCheckpointing?: boolean;
  activationFactor?: number;
  shardingStrategy?: ShardingStrategy;
  // data + thresholds
  supportNotes?: SupportNote[];
  tightHeadroomFraction?: number;
}

export interface VerdictAssumptions {
  mode: Mode;
  batchSize: number;
  seqLen: number;
  usableFraction: number;
  optimizer?: Optimizer;
  shardingStrategy?: ShardingStrategy;
  activationCheckpointing?: boolean;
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
  chipsNeeded: number;
  compatibility: CompatibilityResult;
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

/**
 * The heart of will-it-asic: combine memory fit, multi-chip sharding, and
 * compiler/curated compatibility into a single verdict with a full, cited
 * breakdown. Pure and deterministic.
 */
export function evaluate(input: EvaluateInput): VerdictResult {
  const { model, accelerator, mode } = input;
  const batchSize = input.batchSize ?? 1;
  const seqLen = input.seqLen ?? Math.min(model.maxContext ?? DEFAULT_SEQ_LEN, DEFAULT_SEQ_LEN);
  const usableFraction = input.usableFraction ?? DEFAULT_USABLE_FRACTION;
  const tight = input.tightHeadroomFraction ?? DEFAULT_TIGHT_HEADROOM;

  // --- Memory + sharding ---
  let breakdown: InferenceBreakdown | TrainingBreakdown;
  let shardableBytes: number;
  let replicatedBytes: number;
  let optimizer: Optimizer | undefined;
  let shardingStrategy: ShardingStrategy | undefined;

  if (mode === "inference") {
    const inf = inferenceMemory({
      model,
      batchSize,
      seqLen,
      frameworkOverhead: input.frameworkOverhead ?? DEFAULT_FRAMEWORK_OVERHEAD,
    });
    breakdown = inf;
    // Weights + KV shard across tensor/pipeline-parallel chips.
    shardableBytes = inf.total;
    replicatedBytes = 0;
  } else {
    optimizer = input.optimizer ?? "adamw";
    shardingStrategy = input.shardingStrategy ?? "zero3";
    const train = trainingMemory({
      model,
      optimizer,
      batchSize,
      seqLen,
      activationCheckpointing: input.activationCheckpointing,
      activationFactor: input.activationFactor,
      frameworkOverhead: input.frameworkOverhead,
    });
    breakdown = train;
    if (shardingStrategy === "none") {
      // Data-parallel only: the whole model must fit on each chip.
      shardableBytes = 0;
      replicatedBytes = train.total;
    } else {
      // ZeRO-3 / FSDP shard the model states (which divide across chips), while
      // activations stay per chip. Overhead is split proportionally so the parts
      // still sum to the displayed total.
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
  });

  // --- Compatibility ---
  const compatibility = resolveCompatibility({
    model,
    accelerator,
    mode,
    supportNotes: input.supportNotes,
  });

  // --- Combine into a verdict (deterministic precedence) ---
  const reasons: string[] = [];
  let level = curatedToLevel(compatibility);

  // Workload mismatch (e.g. training on an inference-only chip) is unsupported.
  if (!accelerator.workloads.includes(mode)) {
    level = "unsupported";
    reasons.push(`${accelerator.family} ${accelerator.generation} does not support ${mode}.`);
  }

  let verdict: Verdict;
  if (level === "unsupported") {
    verdict = "UNSUPPORTED";
  } else if (!sharding.fits) {
    verdict = "WONT_FIT";
    if (!Number.isFinite(sharding.chipsNeeded)) {
      reasons.push(
        "The per-chip portion (activations + overhead) alone exceeds one chip's usable memory. Try activation checkpointing, a smaller batch, or a shorter context.",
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
  } else if (sharding.headroomFraction < tight) {
    verdict = "TIGHT";
    reasons.push(`Only ${(sharding.headroomFraction * 100).toFixed(0)}% memory headroom per chip.`);
  } else {
    verdict = "RUNS";
    if (sharding.fitsOnOne) {
      reasons.push("Fits on a single chip.");
    } else {
      reasons.push(`Fits across ${sharding.chipsNeeded} chips.`);
    }
  }

  reasons.push(...compatibility.reasons);

  const citations = dedupeCitations([
    accelerator.memory.capacityGiB.source,
    ...compatibility.citations,
  ]);

  return {
    verdict,
    acceleratorId: accelerator.id,
    mode,
    memory: { totalBytes: breakdown.total, breakdown },
    sharding,
    chipsNeeded: sharding.chipsNeeded,
    compatibility,
    reasons,
    citations,
    assumptions: {
      mode,
      batchSize,
      seqLen,
      usableFraction,
      optimizer,
      shardingStrategy,
      activationCheckpointing: input.activationCheckpointing,
    },
  };
}
