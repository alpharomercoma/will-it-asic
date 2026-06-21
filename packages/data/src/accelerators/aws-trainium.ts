import type { Accelerator, Citation } from "@will-it-asic/core";

const ACCESSED = "2026-06-21";

const trn1Page: Citation = {
  url: "https://aws.amazon.com/ec2/instance-types/trn1/",
  title: "Amazon EC2 Trn1 Instances",
  publisher: "Amazon Web Services",
  accessed: ACCESSED,
};
const trn1Arch: Citation = {
  url: "https://awsdocs-neuron.readthedocs-hosted.com/en/v2.9.1/general/arch/neuron-hardware/trainium.html",
  title: "Trainium architecture — AWS Neuron Documentation",
  publisher: "Amazon Web Services",
  accessed: ACCESSED,
};
const trn2Arch: Citation = {
  url: "https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium2.html",
  title: "Trainium2 architecture — AWS Neuron Documentation",
  publisher: "Amazon Web Services",
  accessed: ACCESSED,
};
const trn2Page: Citation = {
  url: "https://aws.amazon.com/ec2/instance-types/trn2/",
  title: "Amazon EC2 Trn2 Instances",
  publisher: "Amazon Web Services",
  accessed: ACCESSED,
};
const trn3Arch: Citation = {
  url: "https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium3.html",
  title: "Trainium3 architecture — AWS Neuron Documentation",
  publisher: "Amazon Web Services",
  accessed: ACCESSED,
};
const trn3News: Citation = {
  url: "https://aws.amazon.com/about-aws/whats-new/2025/12/amazon-ec2-trn3-ultraservers/",
  title: "Amazon EC2 Trn3 UltraServers are now available",
  publisher: "Amazon Web Services",
  accessed: ACCESSED,
};
const inf2Arch: Citation = {
  url: "https://awsdocs-neuron.readthedocs-hosted.com/en/latest/general/arch/neuron-hardware/inferentia2.html",
  title: "Inferentia2 architecture — AWS Neuron Documentation",
  publisher: "Amazon Web Services",
  accessed: ACCESSED,
};
const inf2Page: Citation = {
  url: "https://aws.amazon.com/ec2/instance-types/inf2/",
  title: "Amazon EC2 Inf2 Instances",
  publisher: "Amazon Web Services",
  accessed: ACCESSED,
};

const NEURON_FRAMEWORKS = ["pytorch", "jax", "tensorflow"] as const;

export const awsTrainium: Accelerator[] = [
  {
    id: "trainium1",
    kind: "asic",
    vendor: "aws",
    family: "Trainium",
    generation: "Trainium1 (Trn1)",
    chipName: { value: "AWS Trainium", source: trn1Arch },
    releaseYear: { value: 2022, source: trn1Page },
    availability: { value: "cloud-only", source: trn1Page },
    workloads: ["training", "inference"],
    compute: {
      bf16: { dense: 190, unit: "TFLOPS", source: trn1Arch, note: "FP16/BF16/cFP8/TF32" },
      fp8: { dense: 190, unit: "TFLOPS", source: trn1Arch, note: "configurable FP8 (cFP8)" },
      int8: { dense: 420, unit: "TOPS", source: trn1Arch },
      fp32: { dense: 47.5, unit: "TFLOPS", source: trn1Arch },
    },
    memory: {
      capacityGiB: { value: 32, source: trn1Arch },
      type: { value: "HBM", source: trn1Arch },
      bandwidthGBs: { value: 820, source: trn1Arch },
    },
    interconnect: {
      name: { value: "NeuronLink-v2", source: trn1Page },
      perChipBandwidthGBs: { value: 768, source: trn1Page, note: "instance aggregate" },
    },
    scale: {
      scaleUnitName: "trn1.32xlarge",
      chipsPerScaleUnit: { value: 16, source: trn1Page },
    },
    software: { compiler: "neuron", frameworks: [...NEURON_FRAMEWORKS], source: trn1Arch },
    pricing: [
      {
        model: "per-instance-hour",
        amountUSD: 21.5,
        per: "trn1.32xlarge-hr",
        source: trn1Page,
        asOf: ACCESSED,
      },
    ],
    sources: [trn1Page, trn1Arch],
  },
  {
    id: "trainium2",
    kind: "asic",
    vendor: "aws",
    family: "Trainium",
    generation: "Trainium2 (Trn2)",
    chipName: { value: "AWS Trainium2", source: trn2Arch },
    releaseYear: { value: 2024, source: trn2Page },
    availability: { value: "cloud-only", source: trn2Page },
    workloads: ["training", "inference"],
    compute: {
      fp8: { dense: 1299, sparse: 2563, unit: "TFLOPS", source: trn2Arch },
      bf16: { dense: 667, sparse: 1264, unit: "TFLOPS", source: trn2Arch, note: "BF16/FP16/TF32" },
      fp32: { dense: 181, unit: "TFLOPS", source: trn2Arch },
    },
    memory: {
      capacityGiB: { value: 96, source: trn2Arch },
      type: { value: "HBM3", source: trn2Arch },
      bandwidthGBs: { value: 2900, source: trn2Arch },
    },
    interconnect: {
      name: { value: "NeuronLink-v3", source: trn2Arch },
      perChipBandwidthGBs: { value: 1280, source: trn2Arch },
    },
    scale: {
      scaleUnitName: "Trn2.48xlarge",
      chipsPerScaleUnit: { value: 16, source: trn2Page },
      maxChipsPerSystem: { value: 64, source: trn2Page, note: "Trn2 UltraServer" },
    },
    software: { compiler: "neuron", frameworks: [...NEURON_FRAMEWORKS], source: trn2Arch },
    pricing: [
      { model: "unknown", note: "Sold via EC2 Capacity Blocks for ML; not publicly listed." },
    ],
    sources: [trn2Page, trn2Arch],
  },
  {
    id: "trainium3",
    kind: "asic",
    vendor: "aws",
    family: "Trainium",
    generation: "Trainium3 (Trn3)",
    chipName: { value: "AWS Trainium3", source: trn3Arch },
    releaseYear: { value: 2025, source: trn3News },
    availability: { value: "cloud-only", source: trn3News },
    workloads: ["training", "inference"],
    compute: {
      fp8: { dense: 2517, unit: "TFLOPS", source: trn3Arch, note: "MXFP8" },
      fp4: { dense: 2517, unit: "TFLOPS", source: trn3Arch, note: "MXFP4" },
      bf16: { dense: 671, unit: "TFLOPS", source: trn3Arch },
      fp32: { dense: 183, unit: "TFLOPS", source: trn3Arch },
    },
    memory: {
      capacityGiB: { value: 144, source: trn3Arch },
      type: { value: "HBM3e", source: trn3Arch },
      bandwidthGBs: { value: 4900, source: trn3Arch },
    },
    interconnect: {
      name: { value: "NeuronLink-v4", source: trn3Arch },
      perChipBandwidthGBs: { value: 2560, source: trn3Arch },
    },
    scale: {
      scaleUnitName: "Trn3 UltraServer",
      chipsPerScaleUnit: { value: 144, source: trn3News },
      maxChipsPerSystem: { value: 144, source: trn3News },
    },
    software: {
      compiler: "neuron",
      frameworks: ["pytorch", "jax"],
      source: trn3Arch,
    },
    pricing: [{ model: "unknown", note: "Not publicly listed at launch." }],
    sources: [trn3News, trn3Arch],
    notes: ["Built on a 3nm process; latest Trainium generation."],
  },
  {
    id: "inferentia2",
    kind: "asic",
    vendor: "aws",
    family: "Inferentia",
    generation: "Inferentia2 (Inf2)",
    chipName: { value: "AWS Inferentia2", source: inf2Arch },
    releaseYear: { value: 2023, source: inf2Page },
    availability: { value: "cloud-only", source: inf2Page },
    workloads: ["inference"],
    compute: {
      bf16: { dense: 190, unit: "TFLOPS", source: inf2Arch, note: "FP16/BF16/cFP8/TF32" },
      int8: { dense: 380, unit: "TOPS", source: inf2Arch },
      fp32: { dense: 47.5, unit: "TFLOPS", source: inf2Arch },
    },
    memory: {
      capacityGiB: { value: 32, source: inf2Arch },
      type: { value: "HBM", source: inf2Arch },
      bandwidthGBs: { value: 820, source: inf2Arch },
    },
    interconnect: {
      name: { value: "NeuronLink-v2", source: inf2Page },
      perChipBandwidthGBs: { value: 192, source: inf2Page },
    },
    scale: {
      scaleUnitName: "inf2.48xlarge",
      chipsPerScaleUnit: { value: 12, source: inf2Page },
    },
    software: { compiler: "neuron", frameworks: [...NEURON_FRAMEWORKS], source: inf2Arch },
    pricing: [
      {
        model: "per-instance-hour",
        amountUSD: 0.76,
        per: "inf2.xlarge-hr",
        source: inf2Page,
        asOf: ACCESSED,
        note: "Smallest instance; from $0.76/hr.",
      },
    ],
    sources: [inf2Page, inf2Arch],
    notes: ["Inference-only sibling of Trainium."],
  },
];
