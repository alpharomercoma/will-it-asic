import type { Accelerator, Citation } from "@will-it-asic/core";

const ACCESSED = "2026-06-21";

const rtx4090: Citation = {
  url: "https://www.nvidia.com/en-us/geforce/graphics-cards/40-series/rtx-4090/",
  title: "GeForce RTX 4090",
  publisher: "NVIDIA",
  accessed: ACCESSED,
};
const rtx5090: Citation = {
  url: "https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5090/",
  title: "GeForce RTX 5090",
  publisher: "NVIDIA",
  accessed: ACCESSED,
};
const rtx6000ada: Citation = {
  url: "https://www.nvidia.com/en-us/products/workstations/rtx-6000/",
  title: "NVIDIA RTX 6000 Ada Generation",
  publisher: "NVIDIA",
  accessed: ACCESSED,
};
const rtxPro6000: Citation = {
  url: "https://www.nvidia.com/en-us/products/workstations/professional-desktop-gpus/rtx-pro-6000/",
  title: "NVIDIA RTX PRO 6000 Blackwell",
  publisher: "NVIDIA",
  accessed: ACCESSED,
};
const h100Datasheet: Citation = {
  url: "https://resources.nvidia.com/en-us-gpu-resources/h100-datasheet-24306",
  title: "NVIDIA H100 Tensor Core GPU Datasheet",
  publisher: "NVIDIA",
  accessed: ACCESSED,
};
const h200Datasheet: Citation = {
  url: "https://www.nvidia.com/en-us/data-center/h200/",
  title: "NVIDIA H200 Tensor Core GPU",
  publisher: "NVIDIA",
  accessed: ACCESSED,
};
const b200Datasheet: Citation = {
  url: "https://resources.nvidia.com/en-us-dgx-systems/dgx-b200-datasheet",
  title: "NVIDIA DGX B200 Datasheet",
  publisher: "NVIDIA",
  accessed: ACCESSED,
};
const h100Price: Citation = {
  url: "https://www.thundercompute.com/blog/nvidia-h100-pricing",
  title: "NVIDIA H100 Pricing (market survey)",
  publisher: "Thunder Compute",
  accessed: ACCESSED,
};
const h200Price: Citation = {
  url: "https://www.thundercompute.com/blog/nvidia-h200-pricing",
  title: "NVIDIA H200 Pricing (market survey)",
  publisher: "Thunder Compute",
  accessed: ACCESSED,
};
const b200Price: Citation = {
  url: "https://www.thundercompute.com/blog/nvidia-b200-pricing",
  title: "NVIDIA B200 Pricing (market survey)",
  publisher: "Thunder Compute",
  accessed: ACCESSED,
};

const runpod: Citation = {
  url: "https://www.runpod.io/pricing",
  title: "RunPod GPU Cloud Pricing",
  publisher: "RunPod",
  accessed: ACCESSED,
};
const nebius: Citation = {
  url: "https://docs.nebius.com/compute/resources/pricing",
  title: "Nebius Compute pricing",
  publisher: "Nebius",
  accessed: ACCESSED,
};
const lambda: Citation = {
  url: "https://lambda.ai/pricing",
  title: "Lambda GPU Cloud Pricing",
  publisher: "Lambda",
  accessed: ACCESSED,
};

const PRICING_ASOF = "2026-06-22";

/** Build a per-GPU-hour rental price entry for a third-party provider. */
function rental(provider: string, amountUSD: number, source: Citation) {
  return {
    model: "per-gpu-hour" as const,
    amountUSD,
    per: "GPU-hr",
    provider,
    isMarketEstimate: true,
    source,
    asOf: PRICING_ASOF,
  };
}

const DENSE = "dense; NVIDIA headline figures include 2:4 sparsity (sparse value shown).";

export const nvidiaGpus: Accelerator[] = [
  {
    id: "rtx-4090",
    kind: "gpu",
    vendor: "nvidia",
    family: "GeForce (Ada Lovelace)",
    generation: "RTX 4090",
    chipName: { value: "GeForce RTX 4090", source: rtx4090 },
    releaseYear: { value: 2022, source: rtx4090 },
    availability: { value: "purchasable", source: rtx4090 },
    workloads: ["training", "inference"],
    compute: { fp32: { dense: 83, unit: "TFLOPS", source: rtx4090, note: "shader FP32" } },
    memory: {
      capacityGiB: { value: 24, source: rtx4090 },
      type: { value: "GDDR6X", source: rtx4090 },
      bandwidthGBs: { value: 1008, source: rtx4090 },
    },
    scale: {
      scaleUnitName: "single card (no NVLink)",
      chipsPerScaleUnit: { value: 1, source: rtx4090 },
    },
    configurations: [
      {
        id: "rtx-4090-1x",
        name: "1× RTX 4090",
        chips: { value: 1, source: rtx4090 },
        isBaseUnit: true,
        pricing: [rental("runpod", 0.69, runpod)],
        source: rtx4090,
      },
    ],
    tdpWatts: { value: 450, source: rtx4090 },
    software: { compiler: "cuda", frameworks: ["pytorch", "jax", "tensorflow"], source: rtx4090 },
    pricing: [{ model: "msrp", amountUSD: 1599, per: "card", source: rtx4090, asOf: ACCESSED }],
    sources: [rtx4090],
    notes: [
      "Consumer card; no NVLink, so memory pooling across cards is over PCIe only.",
      "Marketed at 1321 AI TOPS (FP8, sparse).",
    ],
  },
  {
    id: "rtx-5090",
    kind: "gpu",
    vendor: "nvidia",
    family: "GeForce (Blackwell)",
    generation: "RTX 5090",
    chipName: { value: "GeForce RTX 5090", source: rtx5090 },
    releaseYear: { value: 2025, source: rtx5090 },
    availability: { value: "purchasable", source: rtx5090 },
    workloads: ["training", "inference"],
    // Per-precision dense TFLOPS were not published by NVIDIA for the 5090.
    compute: {},
    memory: {
      capacityGiB: { value: 32, source: rtx5090 },
      type: { value: "GDDR7", source: rtx5090 },
      bandwidthGBs: { value: 1792, source: rtx5090 },
    },
    scale: {
      scaleUnitName: "single card (no NVLink)",
      chipsPerScaleUnit: { value: 1, source: rtx5090 },
    },
    configurations: [
      {
        id: "rtx-5090-1x",
        name: "1× RTX 5090",
        chips: { value: 1, source: rtx5090 },
        isBaseUnit: true,
        pricing: [rental("runpod", 0.99, runpod)],
        source: rtx5090,
      },
    ],
    tdpWatts: { value: 575, source: rtx5090 },
    software: { compiler: "cuda", frameworks: ["pytorch", "jax", "tensorflow"], source: rtx5090 },
    pricing: [{ model: "msrp", amountUSD: 1999, per: "card", source: rtx5090, asOf: ACCESSED }],
    sources: [rtx5090],
    notes: [
      "Consumer card; no NVLink. Adds FP4 (5th-gen Tensor Cores).",
      "Marketed at 3352 AI TOPS (FP4, sparse); per-precision dense TFLOPS not published.",
    ],
  },
  {
    id: "rtx-6000-ada",
    kind: "gpu",
    vendor: "nvidia",
    family: "RTX (Ada Lovelace)",
    generation: "RTX 6000 Ada",
    chipName: { value: "NVIDIA RTX 6000 Ada Generation", source: rtx6000ada },
    releaseYear: { value: 2023, source: rtx6000ada },
    availability: { value: "purchasable", source: rtx6000ada },
    workloads: ["training", "inference"],
    compute: {},
    memory: {
      capacityGiB: { value: 48, source: rtx6000ada },
      type: { value: "GDDR6", source: rtx6000ada, note: "with ECC" },
      bandwidthGBs: { value: 960, source: rtx6000ada },
    },
    scale: {
      scaleUnitName: "single card (no NVLink)",
      chipsPerScaleUnit: { value: 1, source: rtx6000ada },
    },
    configurations: [
      {
        id: "rtx-6000-ada-1x",
        name: "1× RTX 6000 Ada",
        chips: { value: 1, source: rtx6000ada },
        isBaseUnit: true,
        pricing: [rental("runpod", 0.77, runpod)],
        source: rtx6000ada,
      },
    ],
    tdpWatts: { value: 300, source: rtx6000ada },
    software: {
      compiler: "cuda",
      frameworks: ["pytorch", "jax", "tensorflow"],
      source: rtx6000ada,
    },
    pricing: [{ model: "msrp", amountUSD: 6800, per: "card", source: rtx6000ada, asOf: ACCESSED }],
    sources: [rtx6000ada],
    notes: ["Workstation card; 48 GB ECC. Per-precision dense TFLOPS not published by NVIDIA."],
  },
  {
    id: "rtx-pro-6000-blackwell",
    kind: "gpu",
    vendor: "nvidia",
    family: "RTX PRO (Blackwell)",
    generation: "RTX PRO 6000 Blackwell",
    chipName: { value: "NVIDIA RTX PRO 6000 Blackwell", source: rtxPro6000 },
    releaseYear: { value: 2025, source: rtxPro6000 },
    availability: { value: "purchasable", source: rtxPro6000 },
    workloads: ["training", "inference"],
    compute: { fp32: { dense: 120, unit: "TFLOPS", source: rtxPro6000 } },
    memory: {
      capacityGiB: { value: 96, source: rtxPro6000 },
      type: { value: "GDDR7", source: rtxPro6000, note: "with ECC" },
      bandwidthGBs: { value: 1792, source: rtxPro6000 },
    },
    scale: {
      scaleUnitName: "single card (no NVLink)",
      chipsPerScaleUnit: { value: 1, source: rtxPro6000 },
    },
    configurations: [
      {
        id: "rtx-pro-6000-1x",
        name: "1× RTX PRO 6000 Blackwell",
        chips: { value: 1, source: rtxPro6000 },
        isBaseUnit: true,
        pricing: [rental("runpod", 2.09, runpod), rental("nebius", 1.8, nebius)],
        source: rtxPro6000,
      },
    ],
    tdpWatts: { value: 600, source: rtxPro6000 },
    software: {
      compiler: "cuda",
      frameworks: ["pytorch", "jax", "tensorflow"],
      source: rtxPro6000,
    },
    pricing: [{ model: "msrp", amountUSD: 13250, per: "card", source: rtxPro6000, asOf: ACCESSED }],
    sources: [rtxPro6000],
    notes: ["Workstation/server card; 96 GB ECC. Marketed up to 4 PFLOPS FP4 (sparse)."],
  },
  {
    id: "h100-sxm",
    kind: "gpu",
    vendor: "nvidia",
    family: "Hopper",
    generation: "H100 SXM",
    chipName: { value: "NVIDIA H100 SXM", source: h100Datasheet },
    releaseYear: { value: 2022, source: h100Datasheet },
    availability: { value: "cloud-and-purchasable", source: h100Datasheet },
    workloads: ["training", "inference"],
    compute: {
      fp64: { dense: 34, unit: "TFLOPS", source: h100Datasheet },
      fp32: { dense: 67, unit: "TFLOPS", source: h100Datasheet },
      tf32: { dense: 494.5, sparse: 989, unit: "TFLOPS", source: h100Datasheet, note: DENSE },
      bf16: { dense: 989.5, sparse: 1979, unit: "TFLOPS", source: h100Datasheet, note: DENSE },
      fp8: { dense: 1979, sparse: 3958, unit: "TFLOPS", source: h100Datasheet, note: DENSE },
      int8: { dense: 1979, sparse: 3958, unit: "TOPS", source: h100Datasheet, note: DENSE },
    },
    memory: {
      capacityGiB: { value: 80, source: h100Datasheet },
      type: { value: "HBM3", source: h100Datasheet },
      bandwidthGBs: { value: 3350, source: h100Datasheet },
    },
    interconnect: {
      name: { value: "NVLink (4th gen)", source: h100Datasheet },
      perChipBandwidthGBs: { value: 900, source: h100Datasheet },
    },
    scale: {
      scaleUnitName: "HGX/DGX 8-GPU",
      chipsPerScaleUnit: { value: 8, source: h100Datasheet, note: "NVLink domain" },
    },
    configurations: [
      {
        id: "h100-sxm-1x",
        name: "1× H100 SXM",
        chips: { value: 1, source: h100Datasheet },
        isBaseUnit: true,
        pricing: [
          rental("runpod", 2.69, runpod),
          rental("nebius", 3.85, nebius),
          rental("lambda", 3.99, lambda),
        ],
        source: h100Datasheet,
      },
      {
        id: "h100-sxm-4x",
        name: "4× H100 SXM (half HGX node)",
        chips: { value: 4, source: h100Datasheet },
        pricing: [
          rental("runpod", 2.69, runpod),
          rental("nebius", 3.85, nebius),
          rental("lambda", 3.99, lambda),
        ],
        source: h100Datasheet,
      },
      {
        id: "h100-sxm-8x",
        name: "8× H100 SXM (HGX/DGX node)",
        chips: { value: 8, source: h100Datasheet },
        pricing: [
          rental("runpod", 2.69, runpod),
          rental("nebius", 3.85, nebius),
          rental("lambda", 3.99, lambda),
        ],
        source: h100Datasheet,
      },
    ],
    tdpWatts: { value: 700, source: h100Datasheet },
    software: {
      compiler: "cuda",
      frameworks: ["pytorch", "jax", "tensorflow"],
      source: h100Datasheet,
    },
    pricing: [
      {
        model: "per-gpu-hour",
        amountUSD: 2.5,
        per: "GPU-hr",
        isMarketEstimate: true,
        source: h100Price,
        asOf: ACCESSED,
        note: "Cloud rates vary widely (about $2 to $4/GPU-hr); no single official price.",
      },
    ],
    sources: [h100Datasheet],
  },
  {
    id: "h200-sxm",
    kind: "gpu",
    vendor: "nvidia",
    family: "Hopper",
    generation: "H200 SXM",
    chipName: { value: "NVIDIA H200 SXM", source: h200Datasheet },
    releaseYear: { value: 2023, source: h200Datasheet },
    availability: { value: "cloud-and-purchasable", source: h200Datasheet },
    workloads: ["training", "inference"],
    compute: {
      fp64: { dense: 34, unit: "TFLOPS", source: h100Datasheet, note: "same compute as H100 SXM" },
      fp32: { dense: 67, unit: "TFLOPS", source: h100Datasheet },
      tf32: { dense: 494.5, sparse: 989, unit: "TFLOPS", source: h100Datasheet, note: DENSE },
      bf16: { dense: 989.5, sparse: 1979, unit: "TFLOPS", source: h100Datasheet, note: DENSE },
      fp8: { dense: 1979, sparse: 3958, unit: "TFLOPS", source: h100Datasheet, note: DENSE },
      int8: { dense: 1979, sparse: 3958, unit: "TOPS", source: h100Datasheet, note: DENSE },
    },
    memory: {
      capacityGiB: { value: 141, source: h200Datasheet },
      type: { value: "HBM3e", source: h200Datasheet },
      bandwidthGBs: { value: 4800, source: h200Datasheet },
    },
    interconnect: {
      name: { value: "NVLink (4th gen)", source: h200Datasheet },
      perChipBandwidthGBs: { value: 900, source: h200Datasheet },
    },
    scale: {
      scaleUnitName: "HGX/DGX 8-GPU",
      chipsPerScaleUnit: { value: 8, source: h200Datasheet, note: "NVLink domain" },
    },
    configurations: [
      {
        id: "h200-sxm-1x",
        name: "1× H200 SXM",
        chips: { value: 1, source: h200Datasheet },
        isBaseUnit: true,
        pricing: [rental("runpod", 3.59, runpod), rental("nebius", 4.5, nebius)],
        source: h200Datasheet,
      },
      {
        id: "h200-sxm-4x",
        name: "4× H200 SXM (half HGX node)",
        chips: { value: 4, source: h200Datasheet },
        pricing: [rental("runpod", 3.59, runpod), rental("nebius", 4.5, nebius)],
        source: h200Datasheet,
      },
      {
        id: "h200-sxm-8x",
        name: "8× H200 SXM (HGX/DGX node)",
        chips: { value: 8, source: h200Datasheet },
        pricing: [rental("runpod", 3.59, runpod), rental("nebius", 4.5, nebius)],
        source: h200Datasheet,
      },
    ],
    tdpWatts: { value: 700, source: h200Datasheet },
    software: {
      compiler: "cuda",
      frameworks: ["pytorch", "jax", "tensorflow"],
      source: h200Datasheet,
    },
    pricing: [
      {
        model: "per-gpu-hour",
        amountUSD: 3.95,
        per: "GPU-hr",
        isMarketEstimate: true,
        source: h200Price,
        asOf: ACCESSED,
        note: "Cloud market median; varies by provider.",
      },
    ],
    sources: [h200Datasheet, h100Datasheet],
    notes: ["Same compute as H100 SXM with more (141 GB) and faster (4.8 TB/s) memory."],
  },
  {
    id: "b200-sxm",
    kind: "gpu",
    vendor: "nvidia",
    family: "Blackwell",
    generation: "B200 SXM",
    chipName: { value: "NVIDIA B200 SXM", source: b200Datasheet },
    releaseYear: { value: 2024, source: b200Datasheet },
    availability: { value: "cloud-and-purchasable", source: b200Datasheet },
    workloads: ["training", "inference"],
    compute: {
      fp64: { dense: 40, unit: "TFLOPS", source: b200Datasheet },
      tf32: {
        dense: 1125,
        sparse: 2250,
        unit: "TFLOPS",
        source: b200Datasheet,
        note: "per-GPU; derived from 8-GPU HGX figures",
      },
      bf16: {
        dense: 2250,
        sparse: 4500,
        unit: "TFLOPS",
        source: b200Datasheet,
        note: "per-GPU; derived from 8-GPU HGX figures",
      },
      fp8: {
        dense: 4500,
        sparse: 9000,
        unit: "TFLOPS",
        source: b200Datasheet,
        note: "per-GPU; derived from 8-GPU HGX figures",
      },
      fp4: {
        dense: 9000,
        sparse: 18000,
        unit: "TFLOPS",
        source: b200Datasheet,
        note: "per-GPU; derived from 8-GPU HGX figures",
      },
    },
    memory: {
      capacityGiB: {
        value: 180,
        source: b200Datasheet,
        note: "DGX B200 datasheet: 1,440 GB / 8 GPUs = 180 GB per GPU (as shipped). The B200 GPU's full HBM3e spec is 192 GB.",
      },
      type: { value: "HBM3e", source: b200Datasheet },
      bandwidthGBs: {
        value: 7750,
        source: b200Datasheet,
        note: "≈62 TB/s across 8-GPU HGX B200 ÷ 8",
      },
    },
    interconnect: {
      name: { value: "NVLink (5th gen)", source: b200Datasheet },
      perChipBandwidthGBs: { value: 1800, source: b200Datasheet },
    },
    scale: {
      scaleUnitName: "HGX B200 8-GPU",
      chipsPerScaleUnit: {
        value: 8,
        source: b200Datasheet,
        note: "NVLink domain; GB200 NVL72 scales to 72",
      },
    },
    configurations: [
      {
        id: "b200-sxm-1x",
        name: "1× B200 SXM",
        chips: { value: 1, source: b200Datasheet },
        isBaseUnit: true,
        pricing: [
          rental("runpod", 5.98, runpod),
          rental("nebius", 7.15, nebius),
          rental("lambda", 6.69, lambda),
        ],
        source: b200Datasheet,
      },
      {
        id: "b200-sxm-4x",
        name: "4× B200 SXM (half HGX node)",
        chips: { value: 4, source: b200Datasheet },
        pricing: [
          rental("runpod", 5.98, runpod),
          rental("nebius", 7.15, nebius),
          rental("lambda", 6.69, lambda),
        ],
        source: b200Datasheet,
      },
      {
        id: "b200-sxm-8x",
        name: "8× B200 SXM (HGX node)",
        chips: { value: 8, source: b200Datasheet },
        pricing: [
          rental("runpod", 5.98, runpod),
          rental("nebius", 7.15, nebius),
          rental("lambda", 6.69, lambda),
        ],
        source: b200Datasheet,
      },
    ],
    tdpWatts: { value: 1000, source: b200Datasheet },
    software: {
      compiler: "cuda",
      frameworks: ["pytorch", "jax", "tensorflow"],
      source: b200Datasheet,
    },
    pricing: [
      {
        model: "per-gpu-hour",
        amountUSD: 6,
        per: "GPU-hr",
        isMarketEstimate: true,
        source: b200Price,
        asOf: ACCESSED,
        note: "Cloud rates vary widely (about $3 to $11/GPU-hr).",
      },
    ],
    sources: [b200Datasheet],
    notes: [
      "Per-GPU tensor figures derived from the 8-GPU HGX B200 datasheet (÷8; dense = sparse ÷ 2).",
    ],
  },
];
