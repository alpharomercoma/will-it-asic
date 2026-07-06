import { z } from "zod";
import { Citation, cited, isoDate } from "./citation";

export const Vendor = z.enum(["google", "aws", "intel", "nvidia", "amd", "other"]);
export type Vendor = z.infer<typeof Vendor>;

/** ASICs are domain-specific accelerators; GPUs are the comparison baseline. */
export const AcceleratorKind = z.enum(["asic", "gpu"]);
export type AcceleratorKind = z.infer<typeof AcceleratorKind>;

export const Availability = z.enum([
  "cloud-only",
  "purchasable",
  "cloud-and-purchasable",
  "internal-only",
]);
export type Availability = z.infer<typeof Availability>;

export const Workload = z.enum(["training", "inference"]);
export type Workload = z.infer<typeof Workload>;

/** Numeric precisions a chip's tensor units can run. */
export const Precision = z.enum(["fp64", "fp32", "tf32", "bf16", "fp16", "fp8", "int8", "fp4"]);
export type Precision = z.infer<typeof Precision>;

export const ComputeUnit = z.enum(["TFLOPS", "TOPS"]);
export type ComputeUnit = z.infer<typeof ComputeUnit>;

/** Peak throughput for one precision. `dense` is primary; `sparse` is optional. */
export const ComputeThroughput = z.object({
  dense: z.number().positive(),
  sparse: z.number().positive().optional(),
  unit: ComputeUnit.optional(),
  source: Citation,
  note: z.string().optional(),
});
export type ComputeThroughput = z.infer<typeof ComputeThroughput>;

/** Per-precision peak compute (per chip). Only the precisions that exist are present. */
export const Compute = z.object({
  fp64: ComputeThroughput.optional(),
  fp32: ComputeThroughput.optional(),
  tf32: ComputeThroughput.optional(),
  bf16: ComputeThroughput.optional(),
  fp16: ComputeThroughput.optional(),
  fp8: ComputeThroughput.optional(),
  int8: ComputeThroughput.optional(),
  fp4: ComputeThroughput.optional(),
});
export type Compute = z.infer<typeof Compute>;

export const MemoryType = z.enum([
  "HBM", // generic, when the vendor does not document the HBM generation
  "HBM2",
  "HBM2e",
  "HBM3",
  "HBM3e",
  "GDDR6",
  "GDDR6X",
  "GDDR7",
  "LPDDR5",
  "SRAM",
  "DRAM",
]);
export type MemoryType = z.infer<typeof MemoryType>;

export const MemorySpec = z.object({
  /** Per-chip memory capacity, in GiB (1024^3 bytes). */
  capacityGiB: cited(z.number().positive()),
  type: cited(MemoryType),
  /** Per-chip memory bandwidth, in GB/s. Optional when not published. */
  bandwidthGBs: cited(z.number().positive()).optional(),
});
export type MemorySpec = z.infer<typeof MemorySpec>;

export const Interconnect = z.object({
  name: cited(z.string()),
  perChipBandwidthGBs: cited(z.number().positive()).optional(),
  topology: z.string().optional(),
});
export type Interconnect = z.infer<typeof Interconnect>;

/**
 * The unit across which memory can realistically be aggregated for one job
 * (a pod slice, an instance, a server), plus the full-system maximum.
 */
export const ScaleUnit = z.object({
  scaleUnitName: z.string(),
  chipsPerScaleUnit: cited(z.number().int().positive()),
  maxChipsPerSystem: cited(z.number().int().positive()).optional(),
});
export type ScaleUnit = z.infer<typeof ScaleUnit>;

export const Compiler = z.enum(["xla", "neuron", "synapseai", "cuda", "rocm", "other"]);
export type Compiler = z.infer<typeof Compiler>;

export const Framework = z.enum([
  "jax",
  "pytorch",
  "pytorch-xla",
  "tensorflow",
  "keras",
  "vllm",
  "onnx",
]);
export type Framework = z.infer<typeof Framework>;

export const SoftwareStack = z.object({
  compiler: Compiler,
  frameworks: z.array(Framework).min(1),
  source: Citation,
  notes: z.array(z.object({ text: z.string(), source: Citation })).optional(),
});
export type SoftwareStack = z.infer<typeof SoftwareStack>;

export const PricingModel = z.enum([
  "per-chip-hour",
  "per-instance-hour",
  "per-gpu-hour",
  "msrp",
  "unknown",
]);
export type PricingModel = z.infer<typeof PricingModel>;

export const Pricing = z.object({
  model: PricingModel,
  amountUSD: z.number().nonnegative().optional(),
  /** What the amount is per (e.g. "chip-hr", "trn2.48xlarge-hr", "card"). */
  per: z.string().optional(),
  region: z.string().optional(),
  /**
   * Cloud or marketplace the price is for, lowercase slug. Vendor clouds use
   * "google-cloud" | "aws" | "intel-tiber" | "ibm-cloud"; GPU rental markets use
   * "runpod" | "nebius" | "lambda" | etc. Free-form so new providers need no schema change.
   */
  provider: z.string().optional(),
  /** True when the figure is a third-party market estimate, not a vendor list price. */
  isMarketEstimate: z.boolean().optional(),
  asOf: isoDate.optional(),
  source: Citation.optional(),
  note: z.string().optional(),
});
export type Pricing = z.infer<typeof Pricing>;

/** The host server (CPU + RAM) that an accelerator configuration ships with. */
export const HostMachine = z.object({
  /** Provider machine-type name, e.g. "ct5lp-hightpu-4t", "trn1.32xlarge". */
  machineType: z.string().optional(),
  vcpus: cited(z.number().int().positive()).optional(),
  ramGiB: cited(z.number().positive()).optional(),
  /**
   * Host CPU/processor as published by the vendor, e.g. "Intel Sapphire Rapids",
   * "AMD EPYC 7R13", "Intel Xeon Ice Lake 8375C". Plain string (covered by the
   * configuration's `source`); omit when the host CPU is not published.
   */
  processor: z.string().optional(),
  /** Aggregate host network bandwidth in Gbps (e.g. EFA), when published. */
  nicGbps: cited(z.number().positive()).optional(),
});
export type HostMachine = z.infer<typeof HostMachine>;

/**
 * A concrete, rentable shape of an accelerator: a TPU pod slice (e.g.
 * v5litepod-8), an EC2 instance (trn1.32xlarge), or a server (8× Gaudi3). It
 * pins how many chips you actually get, the host base machine, and what it costs.
 * The engine maps "chips needed" onto the smallest configuration that fits.
 */
export const Configuration = z.object({
  /** Stable slug unique within the accelerator, e.g. "v5litepod-8", "trn1.32xlarge". */
  id: z.string().min(1),
  /** Human-readable label shown in the UI. */
  name: z.string().min(1),
  /** Number of accelerator chips in this configuration. */
  chips: cited(z.number().int().positive()),
  /** The default/base single-host unit for this accelerator (exactly one per chip). */
  isBaseUnit: z.boolean().optional(),
  host: HostMachine.optional(),
  /** Price(s) for this whole configuration (per-hour), one per provider. */
  pricing: z.array(Pricing).optional(),
  source: Citation,
  note: z.string().optional(),
});
export type Configuration = z.infer<typeof Configuration>;

/**
 * A single AI accelerator (ASIC chip or GPU). Adding a new chip to the dataset
 * means writing one object conforming to this schema, no engine changes.
 */
export const Accelerator = z.object({
  /** Stable lowercase slug, e.g. "tpu-v5e", "trainium2", "h100-sxm". */
  id: z.string().regex(/^[a-z0-9-]+$/),
  kind: AcceleratorKind,
  vendor: Vendor,
  /** Product family, e.g. "TPU", "Trainium", "Gaudi", "Hopper". */
  family: z.string().min(1),
  /** Generation/variant label, e.g. "v5e", "Trn2", "Gaudi3". */
  generation: z.string().min(1),
  chipName: cited(z.string()),
  releaseYear: cited(z.number().int()),
  availability: cited(Availability),
  workloads: z.array(Workload).min(1),
  compute: Compute,
  memory: MemorySpec,
  interconnect: Interconnect.optional(),
  scale: ScaleUnit,
  /** Concrete rentable sizes (pod slices / instances / servers). */
  configurations: z.array(Configuration).optional(),
  tdpWatts: cited(z.number().positive()).optional(),
  software: SoftwareStack,
  pricing: z.array(Pricing).optional(),
  /** Catch-all sources (datasheets, overview pages). At least one required. */
  sources: z.array(Citation).min(1),
  /** Free-form caveats shown in the UI (deprecation, roadmap, etc.). */
  notes: z.array(z.string()).optional(),
});
export type Accelerator = z.infer<typeof Accelerator>;
/** Authoring (input) type for data files, before zod applies any coercions. */
export type AcceleratorInput = z.input<typeof Accelerator>;
