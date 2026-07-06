import { GIB } from "./dtype";

/** Default share of a chip's memory usable after runtime reserve + fragmentation. */
export const DEFAULT_USABLE_FRACTION = 0.9;

export interface ShardingInput {
  /** Bytes that can be split across chips (weights/KV for inference; model states for training). */
  shardableBytes: number;
  /** Bytes that must be present on every chip (per-device activations + overhead). */
  replicatedBytes: number;
  /** Per-chip memory capacity, in GiB. */
  capacityGiB: number;
  usableFraction?: number;
  /** Maximum chips that can be ganged together for one job. */
  maxChips: number;
  /** Floor on the chip count (e.g. a pinned tensor-parallel degree). */
  minChips?: number;
}

export interface ShardingResult {
  usableBytesPerChip: number;
  /** Minimum chips required to fit, or Infinity if it can never fit. */
  chipsNeeded: number;
  /** True if it fits within `maxChips`. */
  fits: boolean;
  fitsOnOne: boolean;
  /** Actual per-chip footprint at `chipsNeeded`. */
  perChipBytes: number;
  /** Spare bytes per chip at `chipsNeeded` (negative/0 if it doesn't fit). */
  headroomBytes: number;
  /** headroomBytes / usableBytesPerChip (drives the TIGHT verdict band). */
  headroomFraction: number;
}

/**
 * Solve for the minimum number of chips needed to hold a workload, given a
 * shardable portion and a per-chip replicated portion. Pure and deterministic.
 */
export function solveSharding(input: ShardingInput): ShardingResult {
  const usableFraction = input.usableFraction ?? DEFAULT_USABLE_FRACTION;
  const usableBytesPerChip = input.capacityGiB * GIB * usableFraction;
  const { shardableBytes, replicatedBytes, maxChips } = input;

  const totalOnOne = replicatedBytes + shardableBytes;
  const fitsOnOne = totalOnOne <= usableBytesPerChip;

  // The replicated part must fit on a single chip; otherwise no count works.
  const remainingForShard = usableBytesPerChip - replicatedBytes;
  if (remainingForShard <= 0) {
    return {
      usableBytesPerChip,
      chipsNeeded: Number.POSITIVE_INFINITY,
      fits: false,
      fitsOnOne: false,
      perChipBytes: totalOnOne,
      headroomBytes: usableBytesPerChip - totalOnOne,
      headroomFraction: (usableBytesPerChip - totalOnOne) / usableBytesPerChip,
    };
  }

  const minToFit =
    shardableBytes <= 0 ? 1 : Math.max(1, Math.ceil(shardableBytes / remainingForShard));
  // A pinned parallelism degree (e.g. tensor parallel) raises the chip count.
  const chipsNeeded = Math.max(minToFit, Math.max(1, Math.floor(input.minChips ?? 1)));
  const perChipBytes = replicatedBytes + shardableBytes / chipsNeeded;
  const headroomBytes = usableBytesPerChip - perChipBytes;

  return {
    usableBytesPerChip,
    chipsNeeded,
    fits: chipsNeeded <= maxChips,
    fitsOnOne,
    perChipBytes,
    headroomBytes,
    headroomFraction: headroomBytes / usableBytesPerChip,
  };
}
