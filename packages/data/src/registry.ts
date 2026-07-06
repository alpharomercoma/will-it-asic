import {
  Accelerator,
  InferenceTechniqueInfo,
  SupportNote,
  TechniqueSupportNote,
  TrainingMethodInfo,
  type Vendor,
} from "@will-it-asic/core";
import { awsTrainium } from "./accelerators/aws-trainium";
import { googleTpus } from "./accelerators/google-tpu";
import { intelGaudi } from "./accelerators/intel-gaudi";
import { nvidiaGpus } from "./accelerators/nvidia-gpu";
import { llamaSupport } from "./support/llama";
import {
  inferenceTechniques as inferenceTechniqueList,
  inferenceTechniqueNotes,
} from "./techniques/inference-techniques";
import {
  trainingMethods as trainingMethodList,
  trainingTechniqueNotes,
} from "./techniques/training-methods";

/** Every accelerator in the dataset, validated against the schema at load. */
export const accelerators: Accelerator[] = [
  ...googleTpus,
  ...awsTrainium,
  ...intelGaudi,
  ...nvidiaGpus,
];

/** Curated, cited model support notes. */
export const supportNotes: SupportNote[] = [...llamaSupport];

/** Curated, cited technique×accelerator support notes (drives UNSUPPORTED combos). */
export const techniqueSupportNotes: TechniqueSupportNote[] = [
  ...trainingTechniqueNotes,
  ...inferenceTechniqueNotes,
];

/** Display + citation info for the selectable training methods. */
export const trainingMethods: TrainingMethodInfo[] = trainingMethodList;

/** Display + citation info for the selectable inference techniques. */
export const inferenceTechniques: InferenceTechniqueInfo[] = inferenceTechniqueList;

// Fail fast at import time if any data file drifts from the schema.
for (const accelerator of accelerators) {
  Accelerator.parse(accelerator);
}
for (const note of supportNotes) {
  SupportNote.parse(note);
}
for (const note of techniqueSupportNotes) {
  TechniqueSupportNote.parse(note);
}
for (const info of trainingMethods) {
  TrainingMethodInfo.parse(info);
}
for (const info of inferenceTechniques) {
  InferenceTechniqueInfo.parse(info);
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
