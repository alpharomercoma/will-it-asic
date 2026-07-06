import type { Accelerator, Citation, TechniqueSupportNote } from "../schema";
import type { Mode } from "./compatibility";

/** Confidence that a technique (method/quant) actually runs on a chip. */
export type TechniqueStatus = "supported" | "issues" | "unknown" | "unsupported";

const SEVERITY: Record<TechniqueStatus, number> = {
  supported: 0,
  unknown: 1,
  issues: 2,
  unsupported: 3,
};

export interface TechniqueSupportInput {
  /** Technique slugs relevant to this run, e.g. ["qlora"] or ["int4", "kv-fp8"]. */
  techniques: string[];
  accelerator: Accelerator;
  mode: Mode;
  notes?: TechniqueSupportNote[];
}

export interface TechniqueSupportResult {
  status: TechniqueStatus;
  matched: TechniqueSupportNote[];
  /** Native path to suggest when something is unsupported. */
  nativeAlternative?: string;
  reasons: string[];
  citations: Citation[];
}

function statusFromNote(s: TechniqueSupportNote["status"]): TechniqueStatus {
  switch (s) {
    case "known-good":
      return "supported";
    case "known-issues":
      return "issues";
    case "unsupported":
      return "unsupported";
    default:
      return "unknown";
  }
}

/** A note's `target` matches an accelerator by id, id substring, family, or vendor. */
function targetMatches(accel: Accelerator, target: string): boolean {
  const t = target.toLowerCase();
  return (
    accel.id.toLowerCase() === t ||
    accel.id.toLowerCase().includes(t) ||
    accel.family.toLowerCase().includes(t) ||
    accel.vendor.toLowerCase() === t
  );
}

/**
 * Resolve whether the requested technique(s) are supported on an accelerator,
 * using curated, cited notes. Returns "unknown" when no note matches (so the
 * verdict falls back to model-architecture compatibility); only "unsupported"
 * or "issues" actively downgrade the verdict.
 */
export function resolveTechniqueSupport(input: TechniqueSupportInput): TechniqueSupportResult {
  const notes = input.notes ?? [];
  const wanted = new Set(input.techniques.map((x) => x.toLowerCase()));
  const matched: TechniqueSupportNote[] = [];
  for (const note of notes) {
    if (!wanted.has(note.technique.toLowerCase())) continue;
    if (note.mode !== "both" && note.mode !== input.mode) continue;
    if (!targetMatches(input.accelerator, note.target)) continue;
    matched.push(note);
  }

  if (matched.length === 0) {
    return { status: "unknown", matched, reasons: [], citations: [] };
  }

  let status: TechniqueStatus = "supported";
  let worst: TechniqueSupportNote | undefined;
  const reasons: string[] = [];
  const citations: Citation[] = [];
  for (const note of matched) {
    const s = statusFromNote(note.status);
    if (SEVERITY[s] > SEVERITY[status]) {
      status = s;
      worst = note;
    }
    reasons.push(note.summary);
    citations.push(note.source);
  }

  return { status, matched, nativeAlternative: worst?.nativeAlternative, reasons, citations };
}
