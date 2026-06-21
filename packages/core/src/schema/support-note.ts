import { z } from "zod";
import { Citation, isoDate } from "./citation";

/** Curated, cited assessment of whether a model actually runs on a chip. */
export const SupportStatus = z.enum(["known-good", "known-issues", "unsupported", "untested"]);
export type SupportStatus = z.infer<typeof SupportStatus>;

export const SupportMode = z.enum(["inference", "training", "both"]);
export type SupportMode = z.infer<typeof SupportMode>;

/**
 * A hand-maintained note that overrides the engine's compiler heuristic for a
 * specific model (or model family) on a specific accelerator. Always cited.
 */
export const SupportNote = z.object({
  /** Exact model id or a lowercase substring/family pattern (e.g. "llama-3"). */
  modelPattern: z.string().min(1),
  acceleratorId: z.string().min(1),
  mode: SupportMode,
  status: SupportStatus,
  summary: z.string().min(1),
  source: Citation,
  asOf: isoDate,
});
export type SupportNote = z.infer<typeof SupportNote>;
