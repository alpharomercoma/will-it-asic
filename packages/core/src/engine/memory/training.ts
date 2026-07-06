import type { ModelSpec } from "../../schema/model-spec";
import type { TrainingMethod } from "../../schema/technique";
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

/** LoRA/QLoRA adapters are trained in bf16. */
const ADAPTER_DTYPE: ByteDType = "bf16";
/** QLoRA freezes the base in 4-bit NF4 (~4.1 bits/param with double quantization). */
export const QLORA_BASE_BYTES_PER_PARAM = 0.5;
/** Default LoRA rank (HF PEFT convention) when the caller does not specify one. */
export const DEFAULT_LORA_RANK = 16;
/** Fallback trainable fraction (~1%) when model dims are unknown (LoRA papers: <1%). */
export const DEFAULT_LORA_TRAINABLE_FRACTION = 0.01;
/** LoRA default target modules: the four attention projections (q, k, v, o). */
const LORA_TARGET_MATRICES = 4;

function isPeftMethod(method: TrainingMethod): boolean {
  return method === "lora" || method === "qlora";
}

/**
 * Trainable parameter count for LoRA/QLoRA. When hidden size and layer count are
 * known, compute it exactly from the rank over the q/k/v/o projections:
 * each d×d projection adds r·(d_in + d_out) = 2·r·d params, ×4 matrices ×L layers.
 * Otherwise fall back to a cited default fraction (flagged estimated).
 */
function loraTrainableParams(
  model: ModelSpec,
  rank: number,
): { params: number; estimated: boolean } {
  const hidden = model.hiddenSize;
  const layers = model.numLayers;
  if (hidden != null && layers != null) {
    return { params: layers * LORA_TARGET_MATRICES * 2 * rank * hidden, estimated: false };
  }
  return { params: model.paramsB * 1e9 * DEFAULT_LORA_TRAINABLE_FRACTION, estimated: true };
}

export interface TrainingInput {
  model: ModelSpec;
  /** How the model is trained. Defaults to "full-finetune" (== pretrain memory). */
  method?: TrainingMethod;
  optimizer: Optimizer;
  batchSize: number;
  seqLen: number;
  /** LoRA/QLoRA rank; ignored for full methods. */
  loraRank?: number;
  /** dtype the (frozen or trained) base weights are held in; defaults to model.dtype. */
  weightDtype?: ByteDType;
  activationCheckpointing?: boolean;
  /** Multiplier on the activation estimate; set 0 to ignore activations. */
  activationFactor?: number;
  /** Runtime/fragmentation overhead, as a fraction of model states + activations. */
  frameworkOverhead?: number;
}

export interface TrainingBreakdown {
  /** Trained-portion weights (full model for full methods; adapters for LoRA/QLoRA). */
  weights: number;
  gradients: number;
  optimizerStates: number;
  /** Frozen base weights: 0 for full/pretrain; full base for LoRA/QLoRA. */
  frozenWeights: number;
  activations: number;
  overhead: number;
  total: number;
  /** frozenWeights + weights + gradients + optimizer states: the shardable portion (ZeRO/FSDP). */
  modelStates: number;
  /** Number of trainable parameters (== total for full methods). */
  trainableParams: number;
  method: TrainingMethod;
  activationsEstimated: boolean;
  /** True when trainable params were estimated from a fraction rather than rank×dims. */
  trainableEstimated: boolean;
}

/** Total training memory (bytes) for a model, before any sharding. */
export function trainingMemory(input: TrainingInput): TrainingBreakdown {
  const { model, optimizer, batchSize, seqLen } = input;
  const method = input.method ?? "full-finetune";
  const activationFactor = input.activationFactor ?? DEFAULT_ACTIVATION_FACTOR;
  const overheadFactor = input.frameworkOverhead ?? DEFAULT_TRAINING_OVERHEAD;
  const weightDtype = input.weightDtype ?? model.dtype;

  const params = model.paramsB * 1e9;
  const peft = isPeftMethod(method);

  let trainableParams: number;
  let trainableEstimated = false;
  let frozenWeights: number;

  if (!peft) {
    // Pre-training / full fine-tuning: every parameter is trained.
    trainableParams = params;
    frozenWeights = 0;
  } else {
    const lora = loraTrainableParams(model, input.loraRank ?? DEFAULT_LORA_RANK);
    trainableParams = lora.params;
    trainableEstimated = lora.estimated;
    const baseBytes =
      method === "qlora" ? QLORA_BASE_BYTES_PER_PARAM : bytesPerElement(weightDtype);
    frozenWeights = params * baseBytes;
  }

  const trainedDtype: ByteDType = peft ? ADAPTER_DTYPE : weightDtype;
  const weights = trainableParams * bytesPerElement(trainedDtype);
  const gradients = trainableParams * GRADIENT_BYTES_PER_PARAM;
  const optimizerStates = trainableParams * OPTIMIZER_STATE_BYTES_PER_PARAM[optimizer];
  const modelStates = frozenWeights + weights + gradients + optimizerStates;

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
    frozenWeights,
    activations,
    overhead,
    total: modelStates + activations + overhead,
    modelStates,
    trainableParams,
    method,
    activationsEstimated: dims.estimated,
    trainableEstimated,
  };
}
