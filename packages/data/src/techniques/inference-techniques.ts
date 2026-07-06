import type { Citation, InferenceTechniqueInfo, TechniqueSupportNote } from "@will-it-asic/core";

const ACCESSED = "2026-06-22";

// --- Sources ---
const gptq: Citation = {
  url: "https://arxiv.org/abs/2210.17323",
  title: "GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers",
  publisher: "Frantar et al., arXiv:2210.17323",
  accessed: ACCESSED,
};
const awq: Citation = {
  url: "https://arxiv.org/abs/2306.00978",
  title: "AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration",
  publisher: "Lin et al., arXiv:2306.00978",
  accessed: ACCESSED,
};
const llmInt8: Citation = {
  url: "https://arxiv.org/abs/2208.07339",
  title: "LLM.int8(): 8-bit Matrix Multiplication for Transformers at Scale",
  publisher: "Dettmers et al., arXiv:2208.07339",
  accessed: ACCESSED,
};
const fp8Spec: Citation = {
  url: "https://developer.nvidia.com/blog/nvidia-arm-and-intel-publish-fp8-specification-for-standardization-as-an-interchange-format-for-ai/",
  title: "NVIDIA, Arm, and Intel Publish FP8 Specification",
  publisher: "NVIDIA",
  accessed: ACCESSED,
};
const pagedAttention: Citation = {
  url: "https://arxiv.org/abs/2309.06180",
  title: "Efficient Memory Management for LLM Serving with PagedAttention",
  publisher: "Kwon et al., arXiv:2309.06180",
  accessed: ACCESSED,
};
const vllmKvQuant: Citation = {
  url: "https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html",
  title: "Quantized KV Cache",
  publisher: "vLLM",
  accessed: ACCESSED,
};
const neuronVllm: Citation = {
  url: "https://awsdocs-neuron.readthedocs-hosted.com/en/latest/libraries/nxd-inference/vllm/index.html",
  title: "vLLM on Neuron · AWS Neuron Documentation",
  publisher: "Amazon Web Services",
  accessed: ACCESSED,
};
const tpuInt8: Citation = {
  url: "https://cloud.google.com/blog/products/compute/accurate-quantized-training-aqt-for-tpu-v5e",
  title: "Accurate Quantized Training (AQT) for TPU v5e",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const gaudiQuant: Citation = {
  url: "https://docs.vllm.ai/projects/gaudi/en/latest/features/supported_features.html",
  title: "vLLM on Intel Gaudi · Supported Features",
  publisher: "vLLM / Intel",
  accessed: ACCESSED,
};

export const inferenceTechniques: InferenceTechniqueInfo[] = [
  {
    id: "bf16",
    label: "BF16 / FP16 (baseline)",
    summary: "Full half precision, 2 bytes/param. The baseline every chip supports natively.",
    sources: [fp8Spec],
  },
  {
    id: "fp8",
    label: "FP8",
    summary:
      "8-bit float (E4M3), 1 byte/param, halves weight memory. Native on H100+, TPU v6e+, Trainium2, Gaudi2/3.",
    sources: [fp8Spec],
  },
  {
    id: "int8",
    label: "INT8",
    summary:
      "8-bit integer, 1 byte/param. LLM.int8() keeps outliers in fp16. Native ASIC quant path (Neuron, AQT, INC).",
    sources: [llmInt8],
  },
  {
    id: "int4",
    label: "INT4 (GPTQ / AWQ)",
    summary:
      "4-bit weights (~0.5 byte/param) via GPTQ/AWQ. Kernels are CUDA-optimized; ASICs use INT8 natively instead.",
    sources: [gptq, awq],
  },
  {
    id: "kv-fp8",
    label: "KV cache FP8/INT8",
    summary: "Store the KV cache at 8-bit, halving cache memory vs bf16 for long contexts.",
    sources: [vllmKvQuant],
  },
  {
    id: "tensor-parallel",
    label: "Tensor parallelism",
    summary:
      "Shard weights + KV across N chips; per-chip memory ≈ total / N. Reduces per-chip footprint, not the total.",
    sources: [pagedAttention],
  },
];

/** Curated, cited support for inference quant formats on ASICs. */
export const inferenceTechniqueNotes: TechniqueSupportNote[] = [
  {
    technique: "int4",
    target: "tpu",
    mode: "inference",
    status: "unsupported",
    summary:
      "GPTQ/AWQ 4-bit kernels are CUDA-specific; there is no INT4 weight kernel for XLA/TPU.",
    nativeAlternative: "INT8 via AQT (or FP8 on v6e+)",
    source: tpuInt8,
    asOf: ACCESSED,
  },
  {
    technique: "int4",
    target: "trainium",
    mode: "inference",
    status: "unsupported",
    summary: "Neuron does not provide optimized GPTQ/AWQ 4-bit kernels.",
    nativeAlternative: "INT8 or FP8 via the Neuron SDK",
    source: neuronVllm,
    asOf: ACCESSED,
  },
  {
    technique: "int4",
    target: "inferentia",
    mode: "inference",
    status: "unsupported",
    summary: "Inferentia2 has no optimized GPTQ/AWQ 4-bit kernel path.",
    nativeAlternative: "INT8 or FP8 via the Neuron SDK",
    source: neuronVllm,
    asOf: ACCESSED,
  },
  {
    technique: "int4",
    target: "gaudi",
    mode: "inference",
    status: "unsupported",
    summary: "Gaudi has no native GPTQ/AWQ 4-bit kernel; FP8 is the supported low-precision path.",
    nativeAlternative: "FP8 via Intel Neural Compressor",
    source: gaudiQuant,
    asOf: ACCESSED,
  },
];
