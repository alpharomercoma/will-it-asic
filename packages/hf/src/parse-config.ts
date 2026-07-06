import { type ModelDType, ModelSpec } from "@will-it-asic/core";
import { InsufficientModelDataError } from "./errors";

const DTYPE_BYTES: Record<ModelDType, number> = {
  fp32: 4,
  bf16: 2,
  fp16: 2,
  fp8: 1,
  int8: 1,
  int4: 0.5,
};

function mapDtype(value: unknown): ModelDType {
  switch (String(value ?? "").toLowerCase()) {
    case "float32":
    case "float":
    case "fp32":
      return "fp32";
    case "float16":
    case "fp16":
    case "half":
      return "fp16";
    case "bfloat16":
    case "bf16":
      return "bf16";
    case "float8":
    case "fp8":
    case "float8_e4m3fn":
      return "fp8";
    case "int8":
      return "int8";
    case "int4":
      return "int4";
    default:
      return "bf16";
  }
}

function num(value: unknown): number | undefined {
  return typeof value === "number" && Number.isFinite(value) ? value : undefined;
}

/** Rough transformer parameter count from config dims: 12·L·h² + embeddings. */
function estimateParamsFromConfig(config: Record<string, unknown>): number | undefined {
  const h = num(config.hidden_size);
  const L = num(config.num_hidden_layers);
  const V = num(config.vocab_size);
  if (h == null || L == null) return undefined;
  const transformer = 12 * L * h * h;
  const embeddings = V != null ? 2 * V * h : 0;
  return transformer + embeddings;
}

export interface RawModelData {
  repoId: string;
  revision?: string;
  config?: Record<string, unknown>;
  modelInfo?: {
    safetensors?: { total?: number; parameters?: Record<string, number> };
    gated?: boolean | string;
    pipeline_tag?: string;
  };
  safetensorsIndex?: { metadata?: { total_size?: number } };
}

/**
 * Turn raw Hugging Face Hub data into a validated {@link ModelSpec}, recording
 * where each value came from. Pure — all fetching happens in the client.
 *
 * Param-count priority: model-info API total -> sum of per-dtype counts ->
 * safetensors index total_size ÷ dtype bytes -> estimate from config dims.
 */
export function deriveModelSpec(raw: RawModelData): ModelSpec {
  const config = raw.config ?? {};
  const rev = raw.revision ?? "main";
  const dtype = mapDtype(config.torch_dtype);

  let params: number | undefined;
  let estimated = false;
  const st = raw.modelInfo?.safetensors;
  if (num(st?.total) != null) {
    params = st?.total;
  } else if (st?.parameters) {
    params = Object.values(st.parameters).reduce((a, b) => a + b, 0);
  } else if (num(raw.safetensorsIndex?.metadata?.total_size) != null) {
    params = (raw.safetensorsIndex?.metadata?.total_size as number) / DTYPE_BYTES[dtype];
  } else {
    const est = estimateParamsFromConfig(config);
    if (est != null) {
      params = est;
      estimated = true;
    }
  }
  if (params == null || params <= 0) throw new InsufficientModelDataError(raw.repoId);

  const hidden = num(config.hidden_size);
  const attnHeads = num(config.num_attention_heads);
  const experts = num(config.num_local_experts) ?? num(config.num_experts);
  const expertsPerTok = num(config.num_experts_per_tok) ?? num(config.num_experts_per_token);
  const moeIntermediate = num(config.moe_intermediate_size) ?? num(config.intermediate_size);
  const layers = num(config.num_hidden_layers);

  // Active parameters per token for MoE: subtract the routed-inactive experts'
  // FFN weights from the total. Each SwiGLU expert has ~3·hidden·intermediate
  // params per layer (gate/up/down). Reproduces e.g. Mixtral 8x7B ≈ 12.9B active.
  let activeParams: number | undefined;
  if (
    experts != null &&
    experts > 1 &&
    expertsPerTok != null &&
    moeIntermediate != null &&
    hidden != null &&
    layers != null
  ) {
    const perExpertPerLayer = 3 * hidden * moeIntermediate;
    const inactive = layers * (experts - expertsPerTok) * perExpertPerLayer;
    const active = params - inactive;
    if (active > 0 && active < params) activeParams = active;
  }
  const archList = config.architectures;
  const architecture =
    Array.isArray(archList) && archList.length > 0 ? String(archList[0]) : undefined;

  const configUrl = `https://huggingface.co/${raw.repoId}/resolve/${rev}/config.json`;
  const apiUrl = `https://huggingface.co/api/models/${raw.repoId}`;
  const provenance: Record<string, string> = { paramsB: st ? apiUrl : configUrl };
  if (architecture) provenance.architecture = configUrl;
  if (hidden != null) provenance.hiddenSize = configUrl;

  return ModelSpec.parse({
    id: raw.repoId,
    paramsB: params / 1e9,
    activeParamsB: activeParams != null ? activeParams / 1e9 : undefined,
    paramsEstimated: estimated || undefined,
    isMoE: experts != null && experts > 1 ? true : undefined,
    architecture,
    dtype,
    hiddenSize: hidden,
    numLayers: num(config.num_hidden_layers),
    numAttentionHeads: attnHeads,
    numKeyValueHeads: num(config.num_key_value_heads) ?? attnHeads,
    headDim:
      num(config.head_dim) ??
      (hidden != null && attnHeads != null ? hidden / attnHeads : undefined),
    maxContext: num(config.max_position_embeddings),
    vocabSize: num(config.vocab_size),
    source: "hf-auto",
    provenance,
  } satisfies Record<string, unknown>);
}
