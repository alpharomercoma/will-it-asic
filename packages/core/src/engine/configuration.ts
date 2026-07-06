import type { Accelerator, Configuration, Pricing } from "../schema";

/** A flattened, display-ready cost for a configuration. */
export interface ConfigCost {
  amountUSD?: number;
  per?: string;
  provider?: string;
  asOf?: string;
  isMarketEstimate?: boolean;
  note?: string;
}

export interface PickedConfiguration {
  configuration: Configuration;
  chips: number;
  /** True if this configuration has at least `chipsNeeded` chips. */
  fits: boolean;
  /** Cheapest known per-hour price across providers, if any is published. */
  cost?: ConfigCost;
  /** All pricing entries for the configuration (one per provider). */
  allPricing: Pricing[];
}

/** The default single-host unit (or the smallest configuration if none flagged). */
export function baseConfiguration(a: Accelerator): Configuration | undefined {
  const configs = a.configurations ?? [];
  return configs.find((c) => c.isBaseUnit) ?? configs[0];
}

export function configurationById(a: Accelerator, id: string): Configuration | undefined {
  return (a.configurations ?? []).find((c) => c.id === id);
}

/** Pick the cheapest priced entry; fall back to the first (for the note/provider). */
export function cheapestCost(pricing: Pricing[] | undefined): ConfigCost | undefined {
  if (!pricing?.length) return undefined;
  const priced = pricing.filter((p) => typeof p.amountUSD === "number");
  if (priced.length === 0) {
    const p = pricing[0];
    if (!p) return undefined;
    return { provider: p.provider, asOf: p.asOf, note: p.note };
  }
  const best = priced.reduce((a, b) =>
    (a.amountUSD ?? Number.POSITIVE_INFINITY) <= (b.amountUSD ?? Number.POSITIVE_INFINITY) ? a : b,
  );
  return {
    amountUSD: best.amountUSD,
    per: best.per,
    provider: best.provider,
    asOf: best.asOf,
    isMarketEstimate: best.isMarketEstimate,
    note: best.note,
  };
}

function toPicked(configuration: Configuration, chipsNeeded: number): PickedConfiguration {
  const pricing = configuration.pricing ?? [];
  return {
    configuration,
    chips: configuration.chips.value,
    fits: configuration.chips.value >= chipsNeeded,
    cost: cheapestCost(pricing),
    allPricing: pricing,
  };
}

/**
 * Map a required chip count onto the smallest configuration that holds it. If no
 * configuration is large enough, returns the largest (with `fits: false`).
 */
export function pickConfiguration(
  a: Accelerator,
  chipsNeeded: number,
): PickedConfiguration | undefined {
  const configs = (a.configurations ?? []).slice().sort((x, y) => x.chips.value - y.chips.value);
  const largest = configs[configs.length - 1];
  if (!largest) return undefined;
  const fit = configs.find((c) => c.chips.value >= chipsNeeded);
  return toPicked(fit ?? largest, chipsNeeded);
}

export interface SafeContextInput {
  weightsBytes: number;
  /** KV-cache bytes per token (== kvCache / seqLen at the evaluated seqLen). */
  kvBytesPerToken: number;
  /** Overhead as a fraction of weights + KV (matches inference overhead model). */
  overheadFraction: number;
  usableBytesPerChip: number;
  chips: number;
  maxContext?: number;
}

/**
 * Largest context length (tokens) that still fits, holding weights + per-chip
 * budget fixed. Derived from total = (1 + overhead)·(weights + kvPerToken·tokens).
 * Returns 0 when the weights alone already overflow.
 */
export function safeContextTokens(input: SafeContextInput): number {
  if (input.kvBytesPerToken <= 0) return input.maxContext ?? 0;
  const budget =
    (input.usableBytesPerChip * input.chips) / (1 + input.overheadFraction) - input.weightsBytes;
  if (budget <= 0) return 0;
  const tokens = Math.floor(budget / input.kvBytesPerToken);
  return input.maxContext ? Math.min(tokens, input.maxContext) : tokens;
}
