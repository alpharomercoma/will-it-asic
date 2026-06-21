import { Accelerator, SupportNote, type Vendor } from "@will-it-asic/core";
import { awsTrainium } from "./accelerators/aws-trainium";
import { googleTpus } from "./accelerators/google-tpu";
import { intelGaudi } from "./accelerators/intel-gaudi";
import { nvidiaGpus } from "./accelerators/nvidia-gpu";
import { llamaSupport } from "./support/llama";

/** Every accelerator in the dataset, validated against the schema at load. */
export const accelerators: Accelerator[] = [
  ...googleTpus,
  ...awsTrainium,
  ...intelGaudi,
  ...nvidiaGpus,
];

/** Curated, cited model support notes. */
export const supportNotes: SupportNote[] = [...llamaSupport];

// Fail fast at import time if any data file drifts from the schema.
for (const accelerator of accelerators) {
  Accelerator.parse(accelerator);
}
for (const note of supportNotes) {
  SupportNote.parse(note);
}

const ids = new Set<string>();
for (const a of accelerators) {
  if (ids.has(a.id)) throw new Error(`Duplicate accelerator id: ${a.id}`);
  ids.add(a.id);
}

export const acceleratorsById = new Map(accelerators.map((a) => [a.id, a]));

export function getAcceleratorById(id: string): Accelerator | undefined {
  return acceleratorsById.get(id);
}

export function acceleratorsByVendor(vendor: Vendor): Accelerator[] {
  return accelerators.filter((a) => a.vendor === vendor);
}

/** Stable id list, handy for building selects and static params. */
export const acceleratorIds: string[] = accelerators.map((a) => a.id);
