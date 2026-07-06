import type { ModelSpec } from "../../schema/model-spec";

export interface ModelShape {
  numLayers: number;
  hiddenSize: number;
  estimated: boolean;
}

/**
 * Estimate (layers, hidden) for a decoder LLM from its parameter count, for the
 * case where a user supplies only `paramsB` with no architecture details.
 *
 * Uses the standard approximation P ≈ 12·L·d² for transformer blocks together
 * with the empirical aspect ratio d ≈ 128·L seen across Llama-family models
 * (7B is 32/4096, 13B is 40/5120, 70B is 80/8192). Solving gives L = (P/196608)^(1/3).
 * Conservative for GQA models (assumes MHA), which is the safe direction for a
 * "will it fit" estimate.
 */
export function estimateModelShape(paramsB: number): ModelShape {
  const params = paramsB * 1e9;
  const numLayers = Math.max(1, Math.round((params / 196_608) ** (1 / 3)));
  const hiddenSize = 128 * numLayers;
  return { numLayers, hiddenSize, estimated: true };
}

export interface KvDims {
  numLayers: number;
  kvHeads: number;
  headDim: number;
  estimated: boolean;
}

/**
 * Resolve the dimensions needed for KV-cache math from a model spec, falling
 * back to {@link estimateModelShape} (MHA assumption) when details are missing.
 */
export function resolveKvDims(model: ModelSpec): KvDims {
  const attnHeads = model.numAttentionHeads;
  const kvHeads = model.numKeyValueHeads ?? attnHeads;
  let headDim = model.headDim;
  if (headDim == null && model.hiddenSize != null && attnHeads != null && attnHeads > 0) {
    headDim = model.hiddenSize / attnHeads;
  }

  if (model.numLayers != null && kvHeads != null && headDim != null) {
    return { numLayers: model.numLayers, kvHeads, headDim, estimated: false };
  }

  // Fall back to an estimated shape; treat hidden as the KV width (MHA).
  const shape = estimateModelShape(model.paramsB);
  const numLayers = model.numLayers ?? shape.numLayers;
  const hidden = model.hiddenSize ?? shape.hiddenSize;
  return { numLayers, kvHeads: 1, headDim: hidden, estimated: true };
}
