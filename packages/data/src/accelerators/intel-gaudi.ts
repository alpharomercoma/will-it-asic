import type { Accelerator, Citation } from "@will-it-asic/core";

const ACCESSED = "2026-06-21";

const gaudiArch: Citation = {
  url: "https://docs.habana.ai/en/latest/Gaudi_Overview/Gaudi_Architecture.html",
  title: "Gaudi Architecture · Intel Gaudi Documentation",
  publisher: "Intel",
  accessed: ACCESSED,
};
const hls1Datasheet: Citation = {
  url: "https://habana.ai/wp-content/uploads/pdf/2020/Habana_GAUDI_HLS-1_Datasheet.pdf",
  title: "Habana GAUDI HLS-1 Datasheet",
  publisher: "Intel / Habana Labs",
  accessed: ACCESSED,
};
const dl1: Citation = {
  url: "https://developer.habana.ai/get-started/gaudi-based-amazon-ec2-dl1-training-instances/",
  title: "Gaudi-based Amazon EC2 DL1 Training Instances",
  publisher: "Intel / Habana Labs",
  accessed: ACCESSED,
};
const gaudi2Intel: Citation = {
  url: "https://www.intel.com/content/www/us/en/developer/articles/technical/habana-gaudi2-processor-for-deep-learning.html",
  title: "The Habana Gaudi2 Processor for Deep Learning",
  publisher: "Intel",
  accessed: ACCESSED,
};
const gaudi3Whitepaper: Citation = {
  url: "https://cdrdv2-public.intel.com/817486/gaudi-3-ai-accelerator-white-paper.pdf",
  title: "Intel Gaudi 3 AI Accelerator White Paper",
  publisher: "Intel",
  accessed: ACCESSED,
};
const gaudi2Datasheet: Citation = {
  url: "https://habana.ai/wp-content/uploads/2023/10/HL-225H_Datasheet_10_23.pdf",
  title: "Intel Gaudi 2 HL-225H Datasheet",
  publisher: "Intel",
  accessed: ACCESSED,
};
const gaudi3Newsroom: Citation = {
  url: "https://newsroom.intel.com/artificial-intelligence/vision-2024-enterprise-ai-gaudi-3-open-systems-strategy",
  title: "Intel Unleashes Enterprise AI with Gaudi 3",
  publisher: "Intel Newsroom",
  accessed: ACCESSED,
};

const vantage: Citation = {
  url: "https://instances.vantage.sh/aws/ec2/dl1.24xlarge",
  title: "dl1.24xlarge pricing (Vantage)",
  publisher: "Vantage",
  accessed: ACCESSED,
};
const oemPricing: Citation = {
  url: "https://www.servethehome.com/intel-gaudi-2-8x-oam-ubb-65k-gaudi-3-125k-and-includes-networking/",
  title: "Intel Gaudi 2 8x OAM UBB $65K, Gaudi 3 $125K, and Includes Networking",
  publisher: "ServeTheHome",
  accessed: ACCESSED,
};
const ibmGaudi3: Citation = {
  url: "https://www.ibm.com/products/gpu-ai-accelerator/intel-gaudi3",
  title: "Intel Gaudi 3 AI accelerators on IBM Cloud",
  publisher: "IBM",
  accessed: ACCESSED,
};
const ibmProfiles: Citation = {
  url: "https://cloud.ibm.com/docs/vpc?topic=vpc-vsi_is_profiles",
  title: "IBM Cloud VPC instance profiles (gx3d Gaudi3)",
  publisher: "IBM",
  accessed: ACCESSED,
};

const PRICING_ASOF = "2026-06-22";

const SCALE_OUT_NOTE =
  "Scales out across servers over standard Ethernet (integrated RoCE); the calculator models one 8-card scale-up server.";

export const intelGaudi: Accelerator[] = [
  {
    id: "gaudi1",
    kind: "asic",
    vendor: "intel",
    family: "Gaudi",
    generation: "Gaudi1",
    chipName: { value: "Intel Gaudi (HL-2000)", source: hls1Datasheet },
    releaseYear: { value: 2019, source: hls1Datasheet },
    availability: { value: "cloud-and-purchasable", source: dl1 },
    workloads: ["training", "inference"],
    // Peak TFLOPS by precision were never published for Gaudi1.
    compute: {},
    memory: {
      capacityGiB: { value: 32, source: hls1Datasheet },
      type: { value: "HBM2", source: hls1Datasheet },
      bandwidthGBs: { value: 1000, source: hls1Datasheet },
    },
    interconnect: {
      name: { value: "Integrated RoCE v2", source: hls1Datasheet },
      perChipBandwidthGBs: { value: 250, source: hls1Datasheet, note: "2 Tb/s = 10x100GbE" },
    },
    scale: {
      scaleUnitName: "HLS-1 (8 cards)",
      chipsPerScaleUnit: { value: 8, source: hls1Datasheet },
    },
    configurations: [
      {
        id: "dl1.24xlarge",
        name: "dl1.24xlarge · 8 Gaudi1",
        chips: { value: 8, source: dl1 },
        isBaseUnit: true,
        host: {
          machineType: "dl1.24xlarge",
          vcpus: { value: 96, source: vantage },
          ramGiB: { value: 768, source: vantage },
          processor: "Intel Xeon Platinum 8275CL",
        },
        pricing: [
          {
            model: "per-instance-hour",
            amountUSD: 13.10904,
            per: "dl1.24xlarge-hr",
            provider: "aws",
            region: "us-east-1",
            source: vantage,
            asOf: PRICING_ASOF,
          },
        ],
        source: dl1,
      },
    ],
    tdpWatts: { value: 300, source: hls1Datasheet, note: "HL-205 OAM" },
    software: { compiler: "synapseai", frameworks: ["pytorch", "tensorflow"], source: gaudiArch },
    sources: [hls1Datasheet, gaudiArch, dl1],
    notes: ["Available on AWS EC2 DL1 instances.", SCALE_OUT_NOTE],
  },
  {
    id: "gaudi2",
    kind: "asic",
    vendor: "intel",
    family: "Gaudi",
    generation: "Gaudi2",
    chipName: { value: "Intel Gaudi 2 (HL-225)", source: gaudi2Intel },
    releaseYear: { value: 2022, source: gaudi2Intel },
    availability: { value: "cloud-and-purchasable", source: gaudi2Intel },
    workloads: ["training", "inference"],
    compute: {
      bf16: { dense: 432, unit: "TFLOPS", source: gaudi3Whitepaper, note: "MME" },
      fp8: { dense: 865, unit: "TFLOPS", source: gaudi3Whitepaper, note: "MME" },
    },
    memory: {
      capacityGiB: { value: 96, source: gaudi2Intel },
      type: { value: "HBM2e", source: gaudi2Intel },
      bandwidthGBs: { value: 2450, source: gaudi2Intel },
    },
    interconnect: {
      name: { value: "Integrated RoCE v2", source: gaudi2Intel },
      perChipBandwidthGBs: { value: 300, source: gaudi2Intel, note: "2.4 Tb/s = 24x100GbE" },
    },
    scale: {
      scaleUnitName: "HLS-Gaudi2 (8 cards)",
      chipsPerScaleUnit: { value: 8, source: gaudi2Datasheet },
    },
    configurations: [
      {
        id: "hls-gaudi2",
        name: "HLS-Gaudi2 · 8 cards",
        chips: { value: 8, source: gaudi2Datasheet },
        isBaseUnit: true,
        pricing: [
          {
            model: "msrp",
            amountUSD: 65000,
            per: "8-card system (OEM list, hardware only)",
            isMarketEstimate: true,
            source: oemPricing,
            asOf: PRICING_ASOF,
            note: "OEM list for the 8x OAM baseboard incl. networking; cloud hourly not publicly listed.",
          },
        ],
        source: gaudi2Datasheet,
      },
    ],
    tdpWatts: { value: 600, source: gaudi2Datasheet },
    software: { compiler: "synapseai", frameworks: ["pytorch", "tensorflow"], source: gaudi2Intel },
    sources: [gaudi2Intel, gaudi2Datasheet, gaudi3Whitepaper],
    notes: ["Rented as an 8-card node via Intel Tiber Developer Cloud.", SCALE_OUT_NOTE],
  },
  {
    id: "gaudi3",
    kind: "asic",
    vendor: "intel",
    family: "Gaudi",
    generation: "Gaudi3",
    chipName: { value: "Intel Gaudi 3 (HL-325)", source: gaudi3Newsroom },
    releaseYear: { value: 2024, source: gaudi3Newsroom },
    availability: { value: "cloud-and-purchasable", source: gaudi3Newsroom },
    workloads: ["training", "inference"],
    compute: {
      bf16: { dense: 1835, unit: "TFLOPS", source: gaudi3Whitepaper, note: "MME (Table 1)" },
      fp8: {
        dense: 1835,
        unit: "TFLOPS",
        source: gaudi3Whitepaper,
        note: "MME (Table 1); equal to BF16 on Gaudi3",
      },
    },
    memory: {
      capacityGiB: { value: 128, source: gaudiArch },
      type: { value: "HBM2e", source: gaudiArch },
      bandwidthGBs: { value: 3700, source: gaudiArch },
    },
    interconnect: {
      name: { value: "Integrated RoCE v2", source: gaudiArch },
      perChipBandwidthGBs: { value: 1200, source: gaudi3Newsroom, note: "9.6 Tb/s = 24x200GbE" },
    },
    scale: {
      scaleUnitName: "8-card OAM baseboard",
      chipsPerScaleUnit: { value: 8, source: gaudi3Newsroom },
    },
    configurations: [
      {
        id: "gaudi3-8-card",
        name: "Gaudi 3 · 8-card OAM baseboard",
        chips: { value: 8, source: gaudi3Newsroom },
        isBaseUnit: true,
        host: {
          machineType: "gx3d-160x1792x8gaudi3",
          vcpus: { value: 160, source: ibmProfiles },
          ramGiB: { value: 1792, source: ibmProfiles, note: "IBM Cloud VPC gx3d profile" },
          processor: "Intel Xeon",
        },
        pricing: [
          {
            model: "msrp",
            amountUSD: 125000,
            per: "8-card system (OEM list, hardware only)",
            isMarketEstimate: true,
            source: oemPricing,
            asOf: PRICING_ASOF,
            note: "OEM list for the 8x OAM baseboard incl. networking.",
          },
          {
            model: "unknown",
            provider: "ibm-cloud",
            source: ibmGaudi3,
            note: "Available on IBM Cloud; hourly rate not publicly listed (promo pricing only).",
          },
        ],
        source: gaudi3Newsroom,
      },
    ],
    tdpWatts: { value: 900, source: gaudi3Whitepaper, note: "HL-325L OAM (air-cooled)" },
    software: { compiler: "synapseai", frameworks: ["pytorch", "tensorflow"], source: gaudiArch },
    sources: [gaudi3Newsroom, gaudiArch, gaudi3Whitepaper],
    notes: [
      "Available on IBM Cloud, Intel Tiber Cloud, and OEM systems (Dell, HPE, Lenovo, Supermicro).",
      "Intel roadmap: Gaudi3 may be the last dedicated Gaudi SKU; future accelerators merge into 'Falcon Shores'.",
      SCALE_OUT_NOTE,
    ],
  },
];
