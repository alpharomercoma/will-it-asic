/**
 * First-order serving-throughput estimates, derived only from cited hardware
 * specs (HBM bandwidth and peak compute). These are physical ceilings, not
 * measured numbers: real serving reaches a fraction of them, so they are labelled
 * as ceilings/floors in the UI and never presented as guarantees.
 */

export interface ThroughputInput {
  /** Active parameters per token (count, not billions). For dense models this is
   *  the full parameter count; for MoE it is the routed-active subset. */
  activeParams: number;
  /** Bytes per weight at the served dtype. */
  bytesPerWeight: number;
  /** Total KV-cache bytes read per decode step (the whole cache at this context). */
  kvCacheBytes: number;
  /** Aggregate HBM bandwidth in bytes/sec across all chips used. */
  bandwidthBytesPerSec: number;
  /** Aggregate peak compute in FLOP/sec across all chips (optional). */
  computeFlopsPerSec?: number;
  /** Prompt length (tokens) for the time-to-first-token estimate. */
  promptTokens?: number;
}

export interface ThroughputEstimate {
  /** Peak single-stream decode rate (tokens/sec), the memory-bandwidth ceiling. */
  decodeTokensPerSec: number;
  /** Best-case time to first token (seconds), the compute-bound floor. */
  ttftSeconds?: number;
  /** Which resource binds decode at this size. */
  bound: "memory" | "compute";
}

/**
 * Decode is memory-bandwidth bound: each token streams the active weights plus the
 * KV cache once, so tokens/sec <= bandwidth / bytes-read-per-token. Prefill (TTFT)
 * is compute bound: ~2 FLOP per active parameter per prompt token.
 */
export function estimateThroughput(input: ThroughputInput): ThroughputEstimate {
  const {
    activeParams,
    bytesPerWeight,
    kvCacheBytes,
    bandwidthBytesPerSec,
    computeFlopsPerSec,
    promptTokens,
  } = input;

  const bytesPerToken = activeParams * bytesPerWeight + Math.max(0, kvCacheBytes);
  const memoryBoundTokPerSec =
    bytesPerToken > 0 && bandwidthBytesPerSec > 0 ? bandwidthBytesPerSec / bytesPerToken : 0;

  let bound: "memory" | "compute" = "memory";
  let decode = memoryBoundTokPerSec;
  if (computeFlopsPerSec && computeFlopsPerSec > 0 && activeParams > 0) {
    // Decode does ~2 FLOP per active parameter per token.
    const computeBoundTokPerSec = computeFlopsPerSec / (2 * activeParams);
    if (computeBoundTokPerSec < decode) {
      bound = "compute";
      decode = computeBoundTokPerSec;
    }
  }

  let ttftSeconds: number | undefined;
  if (computeFlopsPerSec && computeFlopsPerSec > 0 && promptTokens && activeParams > 0) {
    // Prefill processes all prompt tokens through ~2 FLOP per active param each.
    ttftSeconds = (2 * activeParams * promptTokens) / computeFlopsPerSec;
  }

  return { decodeTokensPerSec: decode, ttftSeconds, bound };
}
