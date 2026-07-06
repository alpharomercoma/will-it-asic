import type { Accelerator, Citation, Configuration, Pricing } from "@will-it-asic/core";

const ACCESSED = "2026-06-21";
/** Date the per-chip on-demand rates were re-verified in-browser on cloud.google.com/tpu/pricing. */
const PRICING_ASOF = "2026-07-06";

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
  title: "TPU v2 · Cloud TPU documentation",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuV3Doc: Citation = {
  url: "https://docs.cloud.google.com/tpu/docs/v3",
  title: "TPU v3 · Cloud TPU documentation",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuV4Doc: Citation = {
  url: "https://docs.cloud.google.com/tpu/docs/v4",
  title: "TPU v4 · Cloud TPU documentation",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuV5eDoc: Citation = {
  url: "https://docs.cloud.google.com/tpu/docs/v5e",
  title: "TPU v5e · Cloud TPU documentation",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuV5pDoc: Citation = {
  url: "https://docs.cloud.google.com/tpu/docs/v5p",
  title: "TPU v5p · Cloud TPU documentation",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuV6eDoc: Citation = {
  url: "https://docs.cloud.google.com/tpu/docs/v6e",
  title: "TPU v6e (Trillium) · Cloud TPU documentation",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpu7xDoc: Citation = {
  url: "https://docs.cloud.google.com/tpu/docs/tpu7x",
  title: "TPU7x (Ironwood) · Cloud TPU documentation",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuPricing: Citation = {
  url: "https://cloud.google.com/tpu/pricing",
  title: "Cloud TPU pricing",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};
const tpuMachines: Citation = {
  url: "https://docs.cloud.google.com/compute/docs/tpus/tpu-machines",
  title: "TPU host machines in the accelerator-optimized family",
  publisher: "Google Cloud",
  accessed: ACCESSED,
};

const XLA_FRAMEWORKS = ["jax", "pytorch-xla", "tensorflow", "keras"] as const;

// Reusable on-demand prices (per chip-hour). The pricing page carries no
// last-updated date, so `asOf` records when each rate was re-read in a browser.
const V4_PRICE = {
  model: "per-chip-hour",
  amountUSD: 3.22,
  per: "chip-hr",
  provider: "google-cloud",
  region: "us-central2",
  source: tpuPricing,
  asOf: PRICING_ASOF,
} as const;
const V5E_PRICE = {
  model: "per-chip-hour",
  amountUSD: 1.2,
  per: "chip-hr",
  provider: "google-cloud",
  source: tpuPricing,
  asOf: PRICING_ASOF,
} as const;
const V5P_PRICE = {
  model: "per-chip-hour",
  amountUSD: 4.2,
  per: "chip-hr",
  provider: "google-cloud",
  source: tpuPricing,
  asOf: PRICING_ASOF,
} as const;

/**
 * A multi-host TPU pod slice: a chip count reached across several hosts, so it
 * carries no single host machine. Per-chip billing means the price is the
 * generation's per-chip rate regardless of slice size. Single-host units (which
 * carry a `host`) are written out explicitly.
 */
function slice(
  id: string,
  name: string,
  chips: number,
  source: Citation,
  pricing?: Pricing,
  note?: string,
): Configuration {
  return {
    id,
    name,
    chips: { value: chips, source },
    ...(pricing ? { pricing: [pricing] } : {}),
    source,
    ...(note ? { note } : {}),
  };
}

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
    configurations: [
      {
        id: "v3-8",
        name: "v3-8 · 4 chips (single host)",
        chips: {
          value: 4,
          source: tpuV3Doc,
          note: "AcceleratorType counts TensorCores (2 per chip), so v3-8 = 4 chips.",
        },
        isBaseUnit: true,
        source: tpuV3Doc,
      },
      slice("v3-32", "v3-32 · 16 chips", 16, tpuV3Doc),
      slice("v3-128", "v3-128 · 64 chips", 64, tpuV3Doc),
      slice("v3-256", "v3-256 · 128 chips", 128, tpuV3Doc),
      slice("v3-512", "v3-512 · 256 chips", 256, tpuV3Doc),
      slice("v3-1024", "v3-1024 · 512 chips", 512, tpuV3Doc),
      slice("v3-2048", "v3-2048 · 1024 chips (full pod)", 1024, tpuV3Doc),
    ],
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
    configurations: [
      {
        id: "v4-8",
        name: "v4-8 · single host (4 chips)",
        chips: {
          value: 4,
          source: tpuV4Doc,
          note: "v4-8 = 2x2x1 = 4 chips (v4-N counts TensorCores, 2 per chip).",
        },
        isBaseUnit: true,
        host: { machineType: "ct4p-hightpu-4t" },
        pricing: [V4_PRICE],
        source: tpuV4Doc,
      },
      slice("v4-16", "v4-16 · 2x2x2 (8 chips)", 8, tpuV4Doc, V4_PRICE),
      slice("v4-32", "v4-32 · 2x2x4 (16 chips)", 16, tpuV4Doc, V4_PRICE),
      slice("v4-64", "v4-64 · 2x4x4 (32 chips)", 32, tpuV4Doc, V4_PRICE),
      slice("v4-128", "v4-128 · 4x4x4 (64 chips)", 64, tpuV4Doc, V4_PRICE),
      slice("v4-256", "v4-256 · 4x4x8 (128 chips)", 128, tpuV4Doc, V4_PRICE),
      slice("v4-512", "v4-512 · 4x8x8 (256 chips)", 256, tpuV4Doc, V4_PRICE),
      slice("v4-1024", "v4-1024 · 8x8x8 (512 chips)", 512, tpuV4Doc, V4_PRICE),
      slice("v4-2048", "v4-2048 · 8x8x16 (1024 chips)", 1024, tpuV4Doc, V4_PRICE),
      slice(
        "v4-4096",
        "v4-4096 · 8x16x16 (2048 chips)",
        2048,
        tpuV4Doc,
        V4_PRICE,
        "Largest named AcceleratorType (2048 chips); the full pod is 4096 chips.",
      ),
      {
        id: "v4-pod",
        name: "v4 full pod (4096 chips)",
        chips: { value: 4096, source: tpuV4Doc },
        pricing: [V4_PRICE],
        source: tpuV4Doc,
        note: "Full 4096-chip pod via custom topology; the named v4-4096 type is 2048 chips.",
      },
    ],
    tdpWatts: { value: 170, source: tpuV4Doc, note: "mean measured (90/170/192 W min/mean/max)" },
    software: { compiler: "xla", frameworks: [...XLA_FRAMEWORKS], source: tpuV4Doc },
    pricing: [V4_PRICE],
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
    configurations: [
      {
        id: "v5litepod-1",
        name: "v5litepod-1 · 1 chip",
        chips: { value: 1, source: tpuV5eDoc },
        isBaseUnit: true,
        host: {
          machineType: "ct5lp-hightpu-1t",
          vcpus: { value: 24, source: tpuV5eDoc },
          ramGiB: { value: 48, source: tpuV5eDoc, note: "host RAM in GB" },
        },
        pricing: [V5E_PRICE],
        source: tpuV5eDoc,
      },
      {
        id: "v5litepod-4",
        name: "v5litepod-4 · 4 chips",
        chips: { value: 4, source: tpuV5eDoc },
        host: {
          machineType: "ct5lp-hightpu-4t",
          vcpus: { value: 112, source: tpuV5eDoc },
          ramGiB: { value: 192, source: tpuV5eDoc, note: "host RAM in GB" },
        },
        pricing: [V5E_PRICE],
        source: tpuV5eDoc,
      },
      {
        id: "v5litepod-8",
        name: "v5litepod-8 · 8 chips (single host)",
        chips: { value: 8, source: tpuV5eDoc },
        host: {
          machineType: "ct5lp-hightpu-8t",
          vcpus: { value: 224, source: tpuV5eDoc },
          ramGiB: { value: 384, source: tpuV5eDoc, note: "host RAM in GB" },
        },
        pricing: [V5E_PRICE],
        source: tpuV5eDoc,
      },
      {
        id: "v5litepod-16",
        name: "v5litepod-16 · 4×4 (multi-host)",
        chips: { value: 16, source: tpuV5eDoc, note: "4x4 topology, ct5lp-hightpu-4t hosts" },
        pricing: [V5E_PRICE],
        source: tpuV5eDoc,
      },
      {
        id: "v5litepod-32",
        name: "v5litepod-32 · 4×8 (multi-host)",
        chips: { value: 32, source: tpuV5eDoc, note: "4x8 topology, ct5lp-hightpu-4t hosts" },
        pricing: [V5E_PRICE],
        source: tpuV5eDoc,
      },
      {
        id: "v5litepod-64",
        name: "v5litepod-64 · 8×8 (multi-host)",
        chips: { value: 64, source: tpuV5eDoc, note: "8x8 topology, ct5lp-hightpu-4t hosts" },
        pricing: [V5E_PRICE],
        source: tpuV5eDoc,
      },
      {
        id: "v5litepod-128",
        name: "v5litepod-128 · 8×16 (multi-host)",
        chips: { value: 128, source: tpuV5eDoc, note: "8x16 topology, ct5lp-hightpu-4t hosts" },
        pricing: [V5E_PRICE],
        source: tpuV5eDoc,
      },
      {
        id: "v5litepod-256",
        name: "v5litepod-256 · full pod (16×16)",
        chips: { value: 256, source: tpuV5eDoc },
        pricing: [V5E_PRICE],
        source: tpuV5eDoc,
        note: "Largest single slice; 16x16 multi-host.",
      },
    ],
    software: { compiler: "xla", frameworks: [...XLA_FRAMEWORKS], source: tpuV5eDoc },
    pricing: [V5E_PRICE],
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
    scale: {
      scaleUnitName: "v5p pod",
      chipsPerScaleUnit: { value: 8960, source: tpuV5pDoc },
      maxChipsPerSystem: {
        value: 6144,
        source: tpuV5pDoc,
        note: "Largest schedulable job is 16x16x24 = 6144 chips; the pod totals 8960.",
      },
    },
    configurations: [
      {
        id: "v5p-8",
        name: "v5p-8 · single host (4 chips)",
        chips: {
          value: 4,
          source: tpuV5pDoc,
          note: "v5p-8 = 2x2x1 = 4 chips (v5p-N counts TensorCores, 2 per chip).",
        },
        isBaseUnit: true,
        host: {
          machineType: "ct5p-hightpu-4t",
          vcpus: { value: 208, source: tpuV5pDoc, note: "104 usable per NUMA node" },
          ramGiB: { value: 448, source: tpuV5pDoc, note: "host RAM in GB; 2 NUMA nodes" },
          processor: "Intel Sapphire Rapids",
        },
        pricing: [V5P_PRICE],
        source: tpuV5pDoc,
      },
      slice("v5p-16", "v5p-16 · 2x2x2 (8 chips)", 8, tpuV5pDoc, V5P_PRICE),
      slice("v5p-32", "v5p-32 · 2x2x4 (16 chips)", 16, tpuV5pDoc, V5P_PRICE),
      slice("v5p-64", "v5p-64 · 2x4x4 (32 chips)", 32, tpuV5pDoc, V5P_PRICE),
      slice("v5p-128", "v5p-128 · 4x4x4 (64 chips)", 64, tpuV5pDoc, V5P_PRICE),
      slice("v5p-256", "v5p-256 · 4x4x8 (128 chips)", 128, tpuV5pDoc, V5P_PRICE),
      slice("v5p-512", "v5p-512 · 4x8x8 (256 chips)", 256, tpuV5pDoc, V5P_PRICE),
      slice("v5p-1024", "v5p-1024 · 8x8x8 (512 chips)", 512, tpuV5pDoc, V5P_PRICE),
      slice(
        "v5p-12288",
        "v5p-12288 · 16x16x24 (6144 chips, largest job)",
        6144,
        tpuV5pDoc,
        V5P_PRICE,
        "Largest single schedulable slice; the pod totals 8960 chips.",
      ),
    ],
    software: { compiler: "xla", frameworks: [...XLA_FRAMEWORKS], source: tpuV5pDoc },
    pricing: [V5P_PRICE],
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
    configurations: [
      {
        id: "v6e-1",
        name: "v6e-1 · 1 chip",
        chips: { value: 1, source: tpuMachines },
        isBaseUnit: true,
        host: {
          machineType: "ct6e-standard-1t",
          vcpus: { value: 44, source: tpuMachines },
          ramGiB: { value: 176, source: tpuMachines, note: "host RAM in GB" },
          processor: "AMD EPYC Genoa",
        },
        source: tpuMachines,
        note: "On-demand price not published in primary sources.",
      },
      {
        id: "v6e-4",
        name: "v6e-4 · 4 chips",
        chips: { value: 4, source: tpuMachines },
        host: {
          machineType: "ct6e-standard-4t",
          vcpus: { value: 180, source: tpuMachines },
          ramGiB: { value: 720, source: tpuMachines, note: "host RAM in GB" },
          processor: "AMD EPYC Genoa",
        },
        source: tpuMachines,
      },
      {
        id: "v6e-8",
        name: "v6e-8 · 8 chips (single host)",
        chips: { value: 8, source: tpuMachines },
        host: {
          machineType: "ct6e-standard-8t",
          vcpus: { value: 360, source: tpuMachines },
          ramGiB: { value: 1440, source: tpuMachines, note: "host RAM in GB" },
          processor: "AMD EPYC Genoa",
        },
        source: tpuMachines,
      },
      slice("v6e-16", "v6e-16 · 4x4 (16 chips)", 16, tpuV6eDoc),
      slice("v6e-64", "v6e-64 · 8x8 (64 chips)", 64, tpuV6eDoc),
      {
        id: "v6e-256",
        name: "v6e-256 · full pod (16x16)",
        chips: { value: 256, source: tpuV6eDoc },
        source: tpuV6eDoc,
      },
    ],
    software: { compiler: "xla", frameworks: [...XLA_FRAMEWORKS], source: tpuV6eDoc },
    sources: [tpuV6eDoc, tpuMachines],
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
    configurations: [
      {
        id: "tpu7x-standard-4t",
        name: "tpu7x single host (4 chips)",
        chips: { value: 4, source: tpu7xDoc },
        isBaseUnit: true,
        host: {
          machineType: "tpu7x-standard-4t",
          vcpus: { value: 224, source: tpu7xDoc },
          ramGiB: { value: 960, source: tpu7xDoc, note: "host RAM in GB" },
          processor: "Intel Emerald Rapids",
        },
        source: tpu7xDoc,
        note: "On-demand price not yet published (GA 2026-03-31).",
      },
      slice("tpu7x-64", "tpu7x · 4x4x4 (64 chips)", 64, tpu7xDoc),
      slice("tpu7x-2048", "tpu7x · 8x16x16 (2048 chips)", 2048, tpu7xDoc),
      {
        id: "tpu7x-pod",
        name: "Ironwood superpod (9216 chips)",
        chips: { value: 9216, source: tpu7xDoc },
        source: tpu7xDoc,
      },
    ],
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
