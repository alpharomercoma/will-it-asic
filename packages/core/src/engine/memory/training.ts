import type { ModelSpec } from "../../schema/model-spec";
import { type ByteDType, bytesPerElement } from "../dtype";
import { resolveKvDims } from "./shape";

export type Optimizer = "adam" | "adamw" | "adam8bit" | "sgd" | "adafactor";

/**
 * Bytes per parameter for the optimizer state, assuming mixed-precision training
 * (bf16 working weights, fp32 gradients, fp32 master copy + moments).
 *
 *  - adam/adamw: fp32 master (4) + first moment (4) + second moment (4) = 12
 *  - adam8bit:   fp32 master (4) + 8-bit moments (1 + 1)                = 6
 *  - sgd:        fp32 master (4)                                        = 4
 *  - adafactor:  fp32 master (4) + factored second moment (~0)         = 4
 *
 * Combined with weights (2) + gradients (4), full Adam totals ~18 bytes/param,
 * the widely cited figure for mixed-precision Adam.
 */
const OPTIMIZER_STATE_BYTES_PER_PARAM: Record<Optimizer, number> = {
  adam: 12,
  adamw: 12,
  adam8bit: 6,
  sgd: 4,
  adafactor: 4,
};

const GRADIENT_BYTES_PER_PARAM = 4; // fp32 gradient accumulation

/** Rough activation-memory constant (bytes scale), deliberately conservative. */
export const DEFAULT_ACTIVATION_FACTOR = 2;
export const DEFAULT_TRAINING_OVERHEAD = 0.1;

export interface TrainingInput {
  model: ModelSpec;
  optimizer: Optimizer;
  batchSize: number;
  seqLen: number;
  activationCheckpointing?: boolean;
  /** Multiplier on the activation estimate; set 0 to ignore activations. */
  activationFactor?: number;
  /** Runtime/fragmentation overhead, as a fraction of model states + activations. */
  frameworkOverhead?: number;
}

export interface TrainingBreakdown {
  weights: number;
  gradients: number;
  optimizerStates: number;
  activations: number;
  overhead: number;
  total: number;
  /** weights + gradients + optimizer states — the shardable portion (ZeRO/FSDP). */
  modelStates: number;
  activationsEstimated: boolean;
}

/** Total training memory (bytes) for a model, before any sharding. */
export function trainingMemory(input: TrainingInput): TrainingBreakdown {
  const { model, optimizer, batchSize, seqLen } = input;
  const activationFactor = input.activationFactor ?? DEFAULT_ACTIVATION_FACTOR;
  const overheadFactor = input.frameworkOverhead ?? DEFAULT_TRAINING_OVERHEAD;

  const params = model.paramsB * 1e9;
  const weights = params * bytesPerElement(model.dtype);
  const gradients = params * GRADIENT_BYTES_PER_PARAM;
  const optimizerStates = params * OPTIMIZER_STATE_BYTES_PER_PARAM[optimizer];
  const modelStates = weights + gradients + optimizerStates;

  const dims = resolveKvDims(model);
  // With activation checkpointing, memory drops roughly from O(L) to O(sqrt(L)).
  const layersTerm = input.activationCheckpointing ? Math.sqrt(dims.numLayers) : dims.numLayers;
  const hidden = model.hiddenSize ?? dims.kvHeads * dims.headDim;
  const actDtype: ByteDType = bytesPerElement(model.dtype) < 2 ? "bf16" : model.dtype;
  const activations =
    activationFactor * batchSize * seqLen * hidden * layersTerm * bytesPerElement(actDtype);

  const overhead = overheadFactor * (modelStates + activations);

  return {
    weights,
    gradients,
    optimizerStates,
    activations,
    overhead,
    total: modelStates + activations + overhead,
    modelStates,
    activationsEstimated: dims.estimated,
  };
}
