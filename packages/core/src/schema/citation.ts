import { z } from "zod";

/** An ISO calendar date, `YYYY-MM-DD`. */
export const isoDate = z.string().regex(/^\d{4}-\d{2}-\d{2}$/, "must be an ISO date (YYYY-MM-DD)");

/**
 * A reference to a primary source backing a value. Every hardware spec in the
 * dataset must carry one of these — that is the core promise of will-it-asic.
 */
export const Citation = z.object({
  /** Direct link to the page/datasheet the value came from. */
  url: z.string().url(),
  /** Human-readable title of the source. */
  title: z.string().min(1),
  /** Who published it (e.g. "Google Cloud", "AWS", "Intel", "NVIDIA"). */
  publisher: z.string().min(1),
  /** When the value was last verified against the source. */
  accessed: isoDate.optional(),
  /** Verbatim snippet from the source that supports the value. */
  quote: z.string().optional(),
  /** Optional web.archive.org snapshot, as defense against link rot. */
  archiveUrl: z.string().url().optional(),
});
export type Citation = z.infer<typeof Citation>;

/**
 * Wraps a value together with the source that backs it. Used for individual
 * spec fields so provenance attaches to the number, not just the chip.
 */
export function cited<T extends z.ZodTypeAny>(value: T) {
  return z.object({
    value,
    source: Citation,
    note: z.string().optional(),
  });
}

/** Inferred shape of a {@link cited} value. */
export type Cited<T> = { value: T; source: Citation; note?: string };
