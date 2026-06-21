import type { Accelerator, Citation, ModelSpec } from "../src/schema";

export function cite(over: Partial<Citation> = {}): Citation {
  return { url: "https://example.com/spec", title: "Spec", publisher: "Vendor", ...over };
}

function c<T>(value: T) {
  return { value, source: cite() };
}

export function makeAccelerator(over: Partial<Accelerator> = {}): Accelerator {
  return {
    id: "test-chip",
    kind: "asic",
    vendor: "google",
    family: "TPU",
    generation: "vTest",
    chipName: c("Test Chip"),
    releaseYear: c(2024),
    availability: c("cloud-only"),
    workloads: ["training", "inference"],
    compute: { bf16: { dense: 100, source: cite() } },
    memory: { capacityGiB: c(80), type: c("HBM3"), bandwidthGBs: c(1000) },
    scale: { scaleUnitName: "pod", chipsPerScaleUnit: c(256) },
    software: { compiler: "xla", frameworks: ["jax"], source: cite() },
    sources: [cite()],
    ...over,
  };
}

export function makeModel(over: Partial<ModelSpec> = {}): ModelSpec {
  return {
    id: "meta-llama/Llama-3.1-8B",
    paramsB: 8,
    dtype: "bf16",
    architecture: "LlamaForCausalLM",
    hiddenSize: 4096,
    numLayers: 32,
    numAttentionHeads: 32,
    numKeyValueHeads: 8,
    headDim: 128,
    maxContext: 131072,
    ...over,
  };
}
