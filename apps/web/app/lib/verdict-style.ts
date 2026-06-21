import type { Verdict } from "@will-it-asic/core";

export interface VerdictStyle {
  label: string;
  text: string;
  bg: string;
  border: string;
  dot: string;
  blurb: string;
}

/** Maps each verdict to its label, Tailwind color classes, and a one-line meaning. */
export const VERDICT_STYLE: Record<Verdict, VerdictStyle> = {
  RUNS: {
    label: "Runs",
    text: "text-runs",
    bg: "bg-runs-soft",
    border: "border-runs",
    dot: "bg-runs",
    blurb: "Fits in memory and the compiler stack supports it.",
  },
  TIGHT: {
    label: "Tight",
    text: "text-tight",
    bg: "bg-tight-soft",
    border: "border-tight",
    dot: "bg-tight",
    blurb: "It fits, but barely — or with known caveats.",
  },
  WONT_FIT: {
    label: "Won't fit",
    text: "text-wontfit",
    bg: "bg-wontfit-soft",
    border: "border-wontfit",
    dot: "bg-wontfit",
    blurb: "Not enough memory across the available chips.",
  },
  UNSUPPORTED: {
    label: "Unsupported",
    text: "text-unsupported",
    bg: "bg-unsupported-soft",
    border: "border-unsupported",
    dot: "bg-unsupported",
    blurb: "The compiler stack or this workload isn't supported.",
  },
  UNKNOWN: {
    label: "Unknown",
    text: "text-unknown",
    bg: "bg-unknown-soft",
    border: "border-unknown",
    dot: "bg-unknown",
    blurb: "Fits in memory, but real-world support is unconfirmed.",
  },
};
