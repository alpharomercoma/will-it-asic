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
  title: "Trainium architecture · AWS Neuron Documentation",
  publisher: "Amazon Web Services",
  accessed: ACCESSED,
};
const trn2Arch: Citation = {
  url: "https://awsdocs-neuron.readthedocs-hosted.com/en/latest/about-neuron/arch/neuron-hardware/trainium2.html",
  title: "Trainium2 architecture · AWS Neuron Documentation",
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
  title: "Trainium3 architecture · AWS Neuron Documentation",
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
  title: "Inferentia2 architecture · AWS Neuron Documentation",
  publisher: "Amazon Web Services",
  accessed: ACCESSED,
};
const inf2Page: Citation = {
  url: "https://aws.amazon.com/ec2/instance-types/inf2/",
  title: "Amazon EC2 Inf2 Instances",
  publisher: "Amazon Web Services",
  accessed: ACCESSED,
};

const vantage: Citation = {
  url: "https://instances.vantage.sh/",
  title: "Amazon EC2 Instance Comparison (Vantage)",
  publisher: "Vantage",
  accessed: ACCESSED,
};

// AWS's own spec tables list the host processor + network bandwidth per instance.
const awsAcSpecs: Citation = {
  url: "https://docs.aws.amazon.com/ec2/latest/instancetypes/ac.html",
  title: "Specifications for Amazon EC2 accelerated computing instances",
  publisher: "Amazon Web Services",
  accessed: "2026-06-22",
};

const PRICING_ASOF = "2026-06-22";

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
    configurations: [
      {
        id: "trn1.2xlarge",
        name: "trn1.2xlarge · 1 Trainium",
        chips: { value: 1, source: vantage },
        isBaseUnit: true,
        host: {
          machineType: "trn1.2xlarge",
          vcpus: { value: 8, source: vantage },
          ramGiB: { value: 32, source: vantage },
          processor: "Intel Xeon Ice Lake 8375C",
        },
        pricing: [
          {
            model: "per-instance-hour",
            amountUSD: 1.344,
            per: "trn1.2xlarge-hr",
            provider: "aws",
            region: "us-east-1",
            source: vantage,
            asOf: PRICING_ASOF,
          },
        ],
        source: vantage,
      },
      {
        id: "trn1.32xlarge",
        name: "trn1.32xlarge · 16 Trainium",
        chips: { value: 16, source: trn1Page },
        host: {
          machineType: "trn1.32xlarge",
          vcpus: { value: 128, source: vantage },
          ramGiB: { value: 512, source: vantage },
          processor: "Intel Xeon Ice Lake 8375C",
          nicGbps: { value: 800, source: awsAcSpecs, note: "8× 100 Gbps EFA" },
        },
        pricing: [
          {
            model: "per-instance-hour",
            amountUSD: 21.5,
            per: "trn1.32xlarge-hr",
            provider: "aws",
            region: "us-east-1",
            source: trn1Page,
            asOf: PRICING_ASOF,
          },
        ],
        source: trn1Page,
      },
      {
        id: "trn1n.32xlarge",
        name: "trn1n.32xlarge · 16 Trainium (1600 Gbps)",
        chips: { value: 16, source: vantage },
        host: {
          machineType: "trn1n.32xlarge",
          vcpus: { value: 128, source: vantage },
          ramGiB: { value: 512, source: vantage },
          processor: "Intel Xeon Ice Lake",
          nicGbps: { value: 1600, source: awsAcSpecs, note: "16× 100 Gbps EFAv2" },
        },
        pricing: [
          {
            model: "per-instance-hour",
            amountUSD: 24.78,
            per: "trn1n.32xlarge-hr",
            provider: "aws",
            region: "us-east-1",
            source: vantage,
            asOf: PRICING_ASOF,
          },
        ],
        source: vantage,
        note: "Enhanced networking (EFAv2, 1600 Gbps).",
      },
    ],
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
    configurations: [
      {
        id: "trn2.48xlarge",
        name: "trn2.48xlarge · 16 Trainium2",
        chips: { value: 16, source: trn2Page },
        isBaseUnit: true,
        host: {
          machineType: "trn2.48xlarge",
          vcpus: { value: 192, source: awsAcSpecs },
          ramGiB: { value: 2048, source: awsAcSpecs },
          processor: "Intel Xeon Sapphire Rapids",
          nicGbps: { value: 3200, source: awsAcSpecs, note: "16× 200 Gbps EFAv3" },
        },
        pricing: [
          {
            model: "unknown",
            provider: "aws",
            source: trn2Page,
            note: "Capacity Blocks for ML only; not publicly listed.",
          },
        ],
        source: trn2Page,
      },
      {
        id: "trn2-ultraserver",
        name: "Trn2 UltraServer · 64 Trainium2",
        chips: { value: 64, source: trn2Page },
        pricing: [
          {
            model: "unknown",
            provider: "aws",
            source: trn2Page,
            note: "Capacity Blocks for ML only; not publicly listed.",
          },
        ],
        source: trn2Page,
        note: "Four Trn2 instances NeuronLink-connected into one 64-chip domain.",
      },
    ],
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
    configurations: [
      {
        id: "trn3-ultraserver",
        name: "Trn3 UltraServer · up to 144 Trainium3",
        chips: { value: 144, source: trn3News },
        isBaseUnit: true,
        pricing: [
          {
            model: "unknown",
            provider: "aws",
            source: trn3News,
            note: "Not publicly listed at launch.",
          },
        ],
        source: trn3News,
      },
    ],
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
    configurations: [
      {
        id: "inf2.xlarge",
        name: "inf2.xlarge · 1 Inferentia2",
        chips: { value: 1, source: vantage },
        isBaseUnit: true,
        host: {
          machineType: "inf2.xlarge",
          vcpus: { value: 4, source: vantage },
          ramGiB: { value: 16, source: vantage },
          processor: "AMD EPYC 7R13",
        },
        pricing: [
          {
            model: "per-instance-hour",
            amountUSD: 0.76,
            per: "inf2.xlarge-hr",
            provider: "aws",
            region: "us-east-1",
            source: inf2Page,
            asOf: PRICING_ASOF,
          },
        ],
        source: inf2Page,
      },
      {
        id: "inf2.8xlarge",
        name: "inf2.8xlarge · 1 Inferentia2",
        chips: { value: 1, source: vantage },
        host: {
          machineType: "inf2.8xlarge",
          vcpus: { value: 32, source: vantage },
          ramGiB: { value: 128, source: vantage },
          processor: "AMD EPYC 7R13",
        },
        pricing: [
          {
            model: "per-instance-hour",
            amountUSD: 1.97,
            per: "inf2.8xlarge-hr",
            provider: "aws",
            region: "us-east-1",
            source: vantage,
            asOf: PRICING_ASOF,
          },
        ],
        source: vantage,
      },
      {
        id: "inf2.24xlarge",
        name: "inf2.24xlarge · 6 Inferentia2",
        chips: { value: 6, source: vantage },
        host: {
          machineType: "inf2.24xlarge",
          vcpus: { value: 96, source: vantage },
          ramGiB: { value: 384, source: vantage },
          processor: "AMD EPYC 7R13",
          nicGbps: { value: 50, source: awsAcSpecs },
        },
        pricing: [
          {
            model: "per-instance-hour",
            amountUSD: 6.49,
            per: "inf2.24xlarge-hr",
            provider: "aws",
            region: "us-east-1",
            source: vantage,
            asOf: PRICING_ASOF,
          },
        ],
        source: vantage,
      },
      {
        id: "inf2.48xlarge",
        name: "inf2.48xlarge · 12 Inferentia2",
        chips: { value: 12, source: inf2Page },
        host: {
          machineType: "inf2.48xlarge",
          vcpus: { value: 192, source: vantage },
          ramGiB: { value: 768, source: vantage },
          processor: "AMD EPYC 7R13",
          nicGbps: { value: 100, source: awsAcSpecs },
        },
        pricing: [
          {
            model: "per-instance-hour",
            amountUSD: 12.98,
            per: "inf2.48xlarge-hr",
            provider: "aws",
            region: "us-east-1",
            source: vantage,
            asOf: PRICING_ASOF,
          },
        ],
        source: inf2Page,
      },
    ],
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
