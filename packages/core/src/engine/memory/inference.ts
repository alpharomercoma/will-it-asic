import type { ModelDType, ModelSpec } from "../../schema/model-spec";
import { type ByteDType, bytesPerElement } from "../dtype";
import { resolveKvDims } from "./shape";

/** Default lump factor for activations + runtime + fragmentation, as a fraction. */
export const DEFAULT_FRAMEWORK_OVERHEAD = 0.2;

/** Bytes to hold the model weights at a given dtype. `paramsB` is in billions. */
export function weightsBytes(paramsB: number, dtype: ByteDType): number {
  return paramsB * 1e9 * bytesPerElement(dtype);
}

export interface KvCacheInput {
  batchSize: number;
  seqLen: number;
  numLayers: number;
  numKVHeads: number;
  headDim: number;
  dtype: ByteDType;
}

/** Bytes for the attention KV cache: K and V, across all layers and tokens. */
export function kvCacheBytes(input: KvCacheInput): number {
  const { batchSize, seqLen, numLayers, numKVHeads, headDim, dtype } = input;
  return 2 * batchSize * seqLen * numLayers * numKVHeads * headDim * bytesPerElement(dtype);
}

/** KV cache is rarely stored below fp16, even when weights are quantized. */
function defaultKvDtype(modelDtype: ModelDType): ByteDType {
  return bytesPerElement(modelDtype) < 1 ? "fp16" : modelDtype;
}

export interface InferenceInput {
  model: ModelSpec;
  batchSize: number;
  seqLen: number;
  /** Activations + runtime + fragmentation, as a fraction of weights+kv. */
  frameworkOverhead?: number;
  /** Override the KV cache dtype (defaults from the model dtype). */
  kvDtype?: ByteDType;
}

export interface InferenceBreakdown {
  weights: number;
  kvCache: number;
  overhead: number;
  total: number;
  /** True when KV dims were estimated from the parameter count. */
  kvEstimated: boolean;
}

/** Total inference memory (bytes) for a model at a given batch and context. */
export function inferenceMemory(input: InferenceInput): InferenceBreakdown {
  const { model, batchSize, seqLen } = input;
  const overheadFactor = input.frameworkOverhead ?? DEFAULT_FRAMEWORK_OVERHEAD;

  const weights = weightsBytes(model.paramsB, model.dtype);
  const kvDtype = input.kvDtype ?? defaultKvDtype(model.dtype);
  const dims = resolveKvDims(model);
  const kvCache = kvCacheBytes({
    batchSize,
    seqLen,
    numLayers: dims.numLayers,
    numKVHeads: dims.kvHeads,
    headDim: dims.headDim,
    dtype: kvDtype,
  });

  const overhead = overheadFactor * (weights + kvCache);
  return {
    weights,
    kvCache,
    overhead,
    total: weights + kvCache + overhead,
    kvEstimated: dims.estimated,
  };
}
