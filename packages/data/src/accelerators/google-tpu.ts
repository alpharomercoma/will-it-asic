import type { Accelerator, Citation } from "@will-it-asic/core";

const ACCESSED = "2026-06-21";

// --- Source documents ---
const tpuHistory: Citation = {
  url: "https://cloud.google.com/transform/ai-specialized-chips-tpu-history-gen-ai",
  title: "TPU transformation: 10 years of our AI-specialized chips",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuV1Blog: Citation = {
  url: "https://cloud.google.com/blog/products/ai-machine-learning/an-in-depth-look-at-googles-first-tensor-processing-unit-tpu",
  title: "An in-depth look at Google's first Tensor Processing Unit (TPU)",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuV2Doc: Citation = {
  url: "https://docs.cloud.google.com/tpu/docs/v2",
  title: "TPU v2 — Cloud TPU documentation",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuV3Doc: Citation = {
  url: "https://docs.cloud.google.com/tpu/docs/v3",
  title: "TPU v3 — Cloud TPU documentation",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuV4Doc: Citation = {
  url: "https://docs.cloud.google.com/tpu/docs/v4",
  title: "TPU v4 — Cloud TPU documentation",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuV5eDoc: Citation = {
  url: "https://docs.cloud.google.com/tpu/docs/v5e",
  title: "TPU v5e — Cloud TPU documentation",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuV5pDoc: Citation = {
  url: "https://docs.cloud.google.com/tpu/docs/v5p",
  title: "TPU v5p — Cloud TPU documentation",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuV6eDoc: Citation = {
  url: "https://docs.cloud.google.com/tpu/docs/v6e",
  title: "TPU v6e (Trillium) — Cloud TPU documentation",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpu7xDoc: Citation = {
  url: "https://docs.cloud.google.com/tpu/docs/tpu7x",
  title: "TPU7x (Ironwood) — Cloud TPU documentation",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuPricing: Citation = {
  url: "https://cloud.google.com/tpu/pricing",
  title: "Cloud TPU pricing",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};

const XLA_FRAMEWORKS = ["jax", "pytorch-xla", "tensorflow", "keras"] as const;

export const googleTpus: Accelerator[] = [
  {
    id: "tpu-v1",
    kind: "asic",
    vendor: "google",
    family: "TPU",
    generation: "v1",
    chipName: { value: "TPU v1", source: tpuV1Blog },
    releaseYear: { value: 2016, source: tpuV1Blog },
    availability: { value: "internal-only", source: tpuV1Blog },
    workloads: ["inference"],
    compute: {
      int8: { dense: 92, unit: "TOPS", source: tpuV1Blog, note: "8-bit matrix multiply peak" },
    },
    memory: {
      capacityGiB: {
        value: 24 / 1024,
        source: tpuV1Blog,
        note: "24 MB on-chip unified buffer (SRAM)",
      },
      type: { value: "SRAM", source: tpuV1Blog },
    },
    scale: { scaleUnitName: "single card", chipsPerScaleUnit: { value: 1, source: tpuV1Blog } },
    tdpWatts: { value: 40, source: tpuV1Blog },
    software: {
      compiler: "xla",
      frameworks: ["tensorflow"],
      source: tpuV1Blog,
    },
    sources: [tpuV1Blog, tpuHistory],
    notes: ["First-generation, inference-only, never sold as a Cloud TPU product."],
  },
  {
    id: "tpu-v2",
    kind: "asic",
    vendor: "google",
    family: "TPU",
    generation: "v2",
    chipName: { value: "TPU v2", source: tpuV2Doc },
    releaseYear: { value: 2017, source: tpuV2Doc },
    availability: { value: "cloud-only", source: tpuV2Doc },
    workloads: ["training", "inference"],
    compute: { bf16: { dense: 45, unit: "TFLOPS", source: tpuV2Doc } },
    memory: {
      capacityGiB: { value: 8, source: tpuV2Doc },
      type: { value: "HBM", source: tpuV2Doc },
      bandwidthGBs: { value: 600, source: tpuV2Doc },
    },
    interconnect: { name: { value: "ICI", source: tpuV2Doc }, topology: "2D torus" },
    scale: { scaleUnitName: "v2 pod", chipsPerScaleUnit: { value: 512, source: tpuV2Doc } },
    software: { compiler: "xla", frameworks: [...XLA_FRAMEWORKS], source: tpuV2Doc },
    sources: [tpuV2Doc],
    notes: ["Cloud TPU API for v2 is no longer under active development."],
  },
  {
    id: "tpu-v3",
    kind: "asic",
    vendor: "google",
    family: "TPU",
    generation: "v3",
    chipName: { value: "TPU v3", source: tpuV3Doc },
    releaseYear: { value: 2018, source: tpuV3Doc },
    availability: { value: "cloud-only", source: tpuV3Doc },
    workloads: ["training", "inference"],
    compute: { bf16: { dense: 123, unit: "TFLOPS", source: tpuV3Doc } },
    memory: {
      capacityGiB: { value: 32, source: tpuV3Doc },
      type: { value: "HBM", source: tpuV3Doc },
      bandwidthGBs: { value: 900, source: tpuV3Doc },
    },
    interconnect: { name: { value: "ICI", source: tpuV3Doc }, topology: "2D torus" },
    scale: { scaleUnitName: "v3 pod", chipsPerScaleUnit: { value: 1024, source: tpuV3Doc } },
    tdpWatts: { value: 220, source: tpuV3Doc, note: "mean measured (123/220/262 W min/mean/max)" },
    software: { compiler: "xla", frameworks: [...XLA_FRAMEWORKS], source: tpuV3Doc },
    sources: [tpuV3Doc],
  },
  {
    id: "tpu-v4",
    kind: "asic",
    vendor: "google",
    family: "TPU",
    generation: "v4",
    chipName: { value: "TPU v4", source: tpuV4Doc },
    releaseYear: { value: 2022, source: tpuV4Doc },
    availability: { value: "cloud-only", source: tpuV4Doc },
    workloads: ["training", "inference"],
    compute: {
      bf16: { dense: 275, unit: "TFLOPS", source: tpuV4Doc },
      int8: { dense: 275, unit: "TOPS", source: tpuV4Doc },
    },
    memory: {
      capacityGiB: { value: 32, source: tpuV4Doc },
      type: { value: "HBM2", source: tpuV4Doc },
      bandwidthGBs: { value: 1200, source: tpuV4Doc },
    },
    interconnect: { name: { value: "ICI", source: tpuV4Doc }, topology: "3D mesh" },
    scale: { scaleUnitName: "v4 pod", chipsPerScaleUnit: { value: 4096, source: tpuV4Doc } },
    tdpWatts: { value: 170, source: tpuV4Doc, note: "mean measured (90/170/192 W min/mean/max)" },
    software: { compiler: "xla", frameworks: [...XLA_FRAMEWORKS], source: tpuV4Doc },
    pricing: [
      {
        model: "per-chip-hour",
        amountUSD: 3.22,
        per: "chip-hr",
        source: tpuPricing,
        asOf: ACCESSED,
      },
    ],
    sources: [tpuV4Doc, tpuPricing],
  },
  {
    id: "tpu-v5e",
    kind: "asic",
    vendor: "google",
    family: "TPU",
    generation: "v5e",
    chipName: { value: "TPU v5e", source: tpuV5eDoc },
    releaseYear: { value: 2023, source: tpuV5eDoc },
    availability: { value: "cloud-only", source: tpuV5eDoc },
    workloads: ["training", "inference"],
    compute: {
      bf16: { dense: 197, unit: "TFLOPS", source: tpuV5eDoc },
      int8: { dense: 393, unit: "TOPS", source: tpuV5eDoc },
    },
    memory: {
      capacityGiB: { value: 16, source: tpuV5eDoc },
      type: { value: "HBM", source: tpuV5eDoc },
      bandwidthGBs: { value: 800, source: tpuV5eDoc },
    },
    interconnect: { name: { value: "ICI", source: tpuV5eDoc }, topology: "2D torus" },
    scale: { scaleUnitName: "v5e pod", chipsPerScaleUnit: { value: 256, source: tpuV5eDoc } },
    software: { compiler: "xla", frameworks: [...XLA_FRAMEWORKS], source: tpuV5eDoc },
    pricing: [
      {
        model: "per-chip-hour",
        amountUSD: 1.2,
        per: "chip-hr",
        source: tpuPricing,
        asOf: ACCESSED,
      },
    ],
    sources: [tpuV5eDoc, tpuPricing],
    notes: ["Cost-optimized generation; single-host serving up to 8 chips."],
  },
  {
    id: "tpu-v5p",
    kind: "asic",
    vendor: "google",
    family: "TPU",
    generation: "v5p",
    chipName: { value: "TPU v5p", source: tpuV5pDoc },
    releaseYear: { value: 2024, source: tpuV5pDoc },
    availability: { value: "cloud-only", source: tpuV5pDoc },
    workloads: ["training", "inference"],
    compute: {
      bf16: { dense: 459, unit: "TFLOPS", source: tpuV5pDoc },
      fp8: { dense: 459, unit: "TFLOPS", source: tpuV5pDoc },
    },
    memory: {
      capacityGiB: { value: 95, source: tpuV5pDoc },
      type: { value: "HBM", source: tpuV5pDoc },
      bandwidthGBs: { value: 2765, source: tpuV5pDoc },
    },
    interconnect: {
      name: { value: "ICI", source: tpuV5pDoc },
      perChipBandwidthGBs: { value: 1200, source: tpuV5pDoc },
      topology: "3D torus",
    },
    scale: { scaleUnitName: "v5p pod", chipsPerScaleUnit: { value: 8960, source: tpuV5pDoc } },
    software: { compiler: "xla", frameworks: [...XLA_FRAMEWORKS], source: tpuV5pDoc },
    pricing: [
      {
        model: "per-chip-hour",
        amountUSD: 4.2,
        per: "chip-hr",
        source: tpuV5pDoc,
        asOf: ACCESSED,
        note: "List price at announcement.",
      },
    ],
    sources: [tpuV5pDoc],
  },
  {
    id: "tpu-v6e",
    kind: "asic",
    vendor: "google",
    family: "TPU",
    generation: "v6e (Trillium)",
    chipName: { value: "TPU v6e Trillium", source: tpuV6eDoc },
    releaseYear: { value: 2024, source: tpuV6eDoc },
    availability: { value: "cloud-only", source: tpuV6eDoc },
    workloads: ["training", "inference"],
    compute: {
      bf16: { dense: 918, unit: "TFLOPS", source: tpuV6eDoc },
      int8: { dense: 1836, unit: "TOPS", source: tpuV6eDoc },
    },
    memory: {
      capacityGiB: { value: 32, source: tpuV6eDoc },
      type: { value: "HBM", source: tpuV6eDoc },
      bandwidthGBs: { value: 1638, source: tpuV6eDoc },
    },
    interconnect: {
      name: { value: "ICI", source: tpuV6eDoc },
      perChipBandwidthGBs: { value: 800, source: tpuV6eDoc },
      topology: "2D torus",
    },
    scale: { scaleUnitName: "v6e pod", chipsPerScaleUnit: { value: 256, source: tpuV6eDoc } },
    software: { compiler: "xla", frameworks: [...XLA_FRAMEWORKS], source: tpuV6eDoc },
    sources: [tpuV6eDoc],
  },
  {
    id: "tpu-v7",
    kind: "asic",
    vendor: "google",
    family: "TPU",
    generation: "v7 (Ironwood)",
    chipName: { value: "TPU7x Ironwood", source: tpu7xDoc },
    releaseYear: { value: 2025, source: tpu7xDoc, note: "Preview 2025, GA 2026" },
    availability: { value: "cloud-only", source: tpu7xDoc },
    workloads: ["training", "inference"],
    compute: {
      bf16: { dense: 2307, unit: "TFLOPS", source: tpu7xDoc },
      fp8: { dense: 4614, unit: "TFLOPS", source: tpu7xDoc },
    },
    memory: {
      capacityGiB: { value: 192, source: tpu7xDoc },
      type: { value: "HBM", source: tpu7xDoc },
      bandwidthGBs: { value: 7380, source: tpu7xDoc },
    },
    interconnect: {
      name: { value: "ICI", source: tpu7xDoc },
      perChipBandwidthGBs: { value: 1200, source: tpu7xDoc },
      topology: "3D torus",
    },
    scale: { scaleUnitName: "Ironwood pod", chipsPerScaleUnit: { value: 9216, source: tpu7xDoc } },
    software: {
      compiler: "xla",
      frameworks: ["jax", "pytorch-xla", "keras", "vllm"],
      source: tpu7xDoc,
      notes: [{ text: "TensorFlow is not supported on Ironwood.", source: tpu7xDoc }],
    },
    sources: [tpu7xDoc],
    notes: ["Latest generation; two TensorCores + four SparseCores per chip."],
  },
];
