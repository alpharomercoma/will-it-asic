import { formatBytes } from "@will-it-asic/core";
import type { Verdict } from "@will-it-asic/core";

const FILL: Record<Verdict, string> = {
  RUNS: "bg-runs",
  TIGHT: "bg-tight",
  WONT_FIT: "bg-wontfit",
  UNSUPPORTED: "bg-unknown",
  UNKNOWN: "bg-unknown",
};

interface Props {
  perChipBytes: number;
  usableBytes: number;
  capacityBytes: number;
  verdict: Verdict;
  chipsNeeded: number;
}

/**
 * Signature element: a per-chip memory occupancy meter. The bar spans one chip's
 * full capacity; a dashed marker shows the usable threshold; the fill shows how
 * much of the chip the workload uses at the chosen shard count.
 */
export function OccupancyMeter({
  perChipBytes,
  usableBytes,
  capacityBytes,
  verdict,
  chipsNeeded,
}: Props) {
  const cap = Math.max(capacityBytes, 1);
  const fillPct = Math.min(100, (perChipBytes / cap) * 100);
  const usablePct = Math.min(100, (usableBytes / cap) * 100);
  const finite = Number.isFinite(chipsNeeded);

  return (
    <div>
      <div className="flex items-baseline justify-between font-mono text-xs text-muted">
        <span>per-chip memory</span>
        <span>
          {finite ? formatBytes(perChipBytes) : "overflow"} / {formatBytes(capacityBytes)}
        </span>
      </div>
      <div className="relative mt-1.5 h-7 w-full overflow-hidden rounded-md border border-line bg-paper">
        <div
          className={`h-full ${FILL[verdict]} transition-[width] duration-500`}
          style={{ width: `${finite ? fillPct : 100}%` }}
        />
        {/* usable threshold marker */}
        <div
          className="absolute top-0 h-full border-l border-dashed border-ink/45"
          style={{ left: `${usablePct}%` }}
          aria-hidden
        />
      </div>
      <div className="mt-1 flex justify-between font-mono text-[0.68rem] text-faint">
        <span>0</span>
        <span style={{ marginRight: `${Math.max(0, 100 - usablePct - 6)}%` }}>
          usable {Math.round(usablePct)}%
        </span>
      </div>
    </div>
  );
}
