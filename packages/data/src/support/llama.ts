import type { Citation, SupportNote } from "@will-it-asic/core";

const ACCESSED = "2026-06-21";

const maxtext: Citation = {
  url: "https://github.com/google/maxtext",
  title: "MaxText — high-performance LLM training/serving on TPU",
  publisher: "Google",
  accessed: ACCESSED,
};
const neuronSamples: Citation = {
  url: "https://github.com/aws-neuron/aws-neuron-samples",
  title: "AWS Neuron Samples (Llama on Trainium/Inferentia)",
  publisher: "Amazon Web Services",
  accessed: ACCESSED,
};
const optimumHabana: Citation = {
  url: "https://github.com/huggingface/optimum-habana",
  title: "optimum-habana — Llama on Intel Gaudi",
  publisher: "Hugging Face / Intel",
  accessed: ACCESSED,
};

/**
 * Curated, cited support notes for the Llama family. These override the engine's
 * compiler heuristic with confirmed real-world support evidence.
 */
export const llamaSupport: SupportNote[] = [
  {
    modelPattern: "llama",
    acceleratorId: "tpu-v5e",
    mode: "both",
    status: "known-good",
    summary: "Llama runs on TPU via JAX/MaxText and PyTorch-XLA; widely demonstrated.",
    source: maxtext,
    asOf: ACCESSED,
  },
  {
    modelPattern: "llama",
    acceleratorId: "tpu-v6e",
    mode: "both",
    status: "known-good",
    summary: "Llama runs on Trillium via JAX/MaxText and vLLM.",
    source: maxtext,
    asOf: ACCESSED,
  },
  {
    modelPattern: "llama",
    acceleratorId: "trainium2",
    mode: "both",
    status: "known-good",
    summary: "Llama supported on Trainium via the AWS Neuron SDK and reference samples.",
    source: neuronSamples,
    asOf: ACCESSED,
  },
  {
    modelPattern: "llama",
    acceleratorId: "gaudi2",
    mode: "both",
    status: "known-good",
    summary: "Llama runs on Gaudi via optimum-habana (PyTorch).",
    source: optimumHabana,
    asOf: ACCESSED,
  },
  {
    modelPattern: "llama",
    acceleratorId: "gaudi3",
    mode: "both",
    status: "known-good",
    summary: "Llama runs on Gaudi 3 via optimum-habana (PyTorch).",
    source: optimumHabana,
    asOf: ACCESSED,
  },
];
