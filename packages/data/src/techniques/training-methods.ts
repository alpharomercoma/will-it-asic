import type { Citation, TechniqueSupportNote, TrainingMethodInfo } from "@will-it-asic/core";

const ACCESSED = "2026-06-22";

// --- Sources ---
const loraPaper: Citation = {
  url: "https://arxiv.org/abs/2106.09685",
  title: "LoRA: Low-Rank Adaptation of Large Language Models",
  publisher: "Hu et al. (Microsoft), arXiv:2106.09685",
  accessed: ACCESSED,
};
const qloraPaper: Citation = {
  url: "https://arxiv.org/abs/2305.14314",
  title: "QLoRA: Efficient Finetuning of Quantized LLMs",
  publisher: "Dettmers et al., arXiv:2305.14314",
  accessed: ACCESSED,
};
const peftDocs: Citation = {
  url: "https://huggingface.co/docs/peft/index",
  title: "PEFT: Parameter-Efficient Fine-Tuning",
  publisher: "Hugging Face",
  accessed: ACCESSED,
};
const fourBitBlog: Citation = {
  url: "https://huggingface.co/blog/4bit-transformers-bitsandbytes",
  title: "Making LLMs even more accessible with bitsandbytes, 4-bit quantization and QLoRA",
  publisher: "Hugging Face",
  accessed: ACCESSED,
};
const transformerMath: Citation = {
  url: "https://blog.eleuther.ai/transformer-math/",
  title: "Transformer Math 101",
  publisher: "EleutherAI",
  accessed: ACCESSED,
};
const hfMemoryAnatomy: Citation = {
  url: "https://huggingface.co/docs/transformers/en/model_memory_anatomy",
  title: "Model training anatomy",
  publisher: "Hugging Face",
  accessed: ACCESSED,
};
const optimumHabana: Citation = {
  url: "https://huggingface.co/docs/optimum/habana/index",
  title: "Optimum for Intel Gaudi",
  publisher: "Hugging Face / Intel",
  accessed: ACCESSED,
};
const neuronTraining: Citation = {
  url: "https://awsdocs-neuron.readthedocs-hosted.com/en/latest/libraries/neuronx-distributed/index.html",
  title: "NeuronX Distributed · AWS Neuron Documentation",
  publisher: "Amazon Web Services",
  accessed: ACCESSED,
};
const aqtBlog: Citation = {
  url: "https://cloud.google.com/blog/products/compute/accurate-quantized-training-aqt-for-tpu-v5e",
  title: "Accurate Quantized Training (AQT) for TPU v5e",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const maxtext: Citation = {
  url: "https://github.com/AI-Hypercomputer/maxtext",
  title: "MaxText · high-performance LLM training in JAX on TPU",
  publisher: "Google / AI-Hypercomputer",
  accessed: ACCESSED,
};

/** Display + citation info for each training method, keyed by `method`. */
export const trainingMethods: TrainingMethodInfo[] = [
  {
    method: "pretrain",
    label: "Pre-training",
    summary:
      "Train from scratch in mixed precision. Full model states are about 16 to 18 bytes/param (2 weights + 2 to 4 grad + 12 Adam) plus activations, the heaviest footprint.",
    trainableNote: "Every parameter is trainable; gradients and optimizer states for all weights.",
    hyperparameters: [
      { name: "optimizer", value: "AdamW", note: "fp32 master + moments (~12 B/param)" },
      { name: "precision", value: "bf16 mixed", note: "bf16 compute, fp32 accumulation" },
      { name: "learning rate", value: "1e-4 to 3e-4", note: "with warmup + cosine decay" },
    ],
    sources: [transformerMath, hfMemoryAnatomy],
  },
  {
    method: "full-finetune",
    label: "Full fine-tuning",
    summary:
      "Update every weight of a pretrained model. Same memory model as pre-training (about 16 to 18 B/param); only the data, LR, and steps differ.",
    trainableNote: "All parameters trainable; identical memory to pre-training.",
    hyperparameters: [
      { name: "optimizer", value: "AdamW" },
      { name: "learning rate", value: "1e-5 to 2e-5", note: "lower than pre-training" },
      { name: "epochs", value: "1 to 3" },
    ],
    sources: [hfMemoryAnatomy, transformerMath],
  },
  {
    method: "lora",
    label: "LoRA",
    summary:
      "Freeze the base model (held in bf16, ~2 B/param) and train small low-rank adapters. Cuts trainable params >100× and optimizer memory ~3×.",
    trainableNote:
      "Only the rank-r A/B adapters on the target projections are trainable; the base carries no gradient or optimizer state.",
    hyperparameters: [
      { name: "rank (r)", value: "8 to 64", note: "default 16" },
      { name: "alpha", value: "16 to 32", note: "scaling = alpha / r" },
      { name: "dropout", value: "0.05" },
      { name: "target modules", value: "q, k, v, o (attention)", note: "optionally MLP" },
      { name: "learning rate", value: "1e-4 to 3e-4", note: "higher than full FT" },
    ],
    sources: [loraPaper, peftDocs],
  },
  {
    method: "qlora",
    label: "QLoRA",
    summary:
      "Quantize the frozen base to 4-bit NF4 (~0.5 B/param) and train bf16 adapters with paged AdamW. Headline: finetune a 65B model on a single 48 GB GPU.",
    trainableNote:
      "Base weights frozen in 4-bit NF4 (double-quantized, ~4.1 bits/param); only bf16 adapters train.",
    hyperparameters: [
      { name: "rank (r)", value: "16 to 64" },
      { name: "alpha", value: "16" },
      { name: "quantization", value: "NF4 + double quant" },
      { name: "optimizer", value: "paged AdamW (8-bit)" },
      { name: "learning rate", value: "1e-4 to 2e-4" },
    ],
    sources: [qloraPaper, fourBitBlog],
  },
];

/**
 * Curated, cited support matrix for training techniques on ASICs. Only the
 * genuinely-broken combos are listed unsupported; supported notes raise confidence.
 */
export const trainingTechniqueNotes: TechniqueSupportNote[] = [
  // QLoRA depends on bitsandbytes 4-bit (NF4) CUDA kernels, not available off-CUDA.
  {
    technique: "qlora",
    target: "tpu",
    mode: "training",
    status: "unsupported",
    summary: "QLoRA relies on bitsandbytes 4-bit (NF4) CUDA kernels, which do not run on XLA/TPU.",
    nativeAlternative: "AQT int8 quantization with MaxText/JAX LoRA",
    source: aqtBlog,
    asOf: ACCESSED,
  },
  {
    technique: "qlora",
    target: "trainium",
    mode: "training",
    status: "unsupported",
    summary: "bitsandbytes 4-bit NF4 kernels are CUDA-only; the Neuron SDK cannot run them.",
    nativeAlternative: "LoRA via NeuronX Distributed (bf16 base) or int8 quantization",
    source: neuronTraining,
    asOf: ACCESSED,
  },
  {
    technique: "qlora",
    target: "gaudi",
    mode: "training",
    status: "unsupported",
    summary: "bitsandbytes 4-bit NF4 kernels are CUDA-only; not available on SynapseAI/Gaudi.",
    nativeAlternative: "LoRA via Optimum-Habana (bf16 base) or FP8 fine-tuning",
    source: optimumHabana,
    asOf: ACCESSED,
  },
  // LoRA (bf16 base) is supported natively across the ASIC stacks.
  {
    technique: "lora",
    target: "gaudi",
    mode: "training",
    status: "known-good",
    summary: "LoRA/PEFT fine-tuning is supported through Optimum-Habana.",
    source: optimumHabana,
    asOf: ACCESSED,
  },
  {
    technique: "lora",
    target: "trainium",
    mode: "training",
    status: "known-good",
    summary: "LoRA fine-tuning is supported via NeuronX Distributed training.",
    source: neuronTraining,
    asOf: ACCESSED,
  },
  {
    technique: "lora",
    target: "tpu",
    mode: "training",
    status: "known-good",
    summary: "LoRA fine-tuning is supported in JAX (MaxText / EasyDeL) on TPU.",
    source: maxtext,
    asOf: ACCESSED,
  },
];
