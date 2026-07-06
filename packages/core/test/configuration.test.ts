import { describe, expect, test } from "vitest";
import {
  baseConfiguration,
  cheapestCost,
  pickConfiguration,
  safeContextTokens,
} from "../src/engine/configuration";
import { GIB } from "../src/engine/dtype";
import type { Accelerator, Configuration } from "../src/schema";
import { cite, makeAccelerator } from "./fixtures";

function config(over: {
  id: string;
  chips: number;
  name?: string;
  isBaseUnit?: boolean;
  host?: Configuration["host"];
  pricing?: Configuration["pricing"];
}): Configuration {
  return {
    id: over.id,
    name: over.name ?? over.id,
    chips: { value: over.chips, source: cite() },
    isBaseUnit: over.isBaseUnit,
    host: over.host,
    pricing: over.pricing,
    source: cite(),
  };
}

function withConfigs(configs: Configuration[]): Accelerator {
  return makeAccelerator({ configurations: configs });
}

describe("pickConfiguration", () => {
  const accel = withConfigs([
    config({ id: "s1", chips: 1, isBaseUnit: true }),
    config({ id: "s8", chips: 8 }),
    config({ id: "s64", chips: 64 }),
  ]);

  test("picks the smallest configuration that fits", () => {
    const r = pickConfiguration(accel, 5);
    expect(r?.configuration.id).toBe("s8");
    expect(r?.fits).toBe(true);
  });

  test("falls back to the largest when nothing fits", () => {
    const r = pickConfiguration(accel, 100);
    expect(r?.configuration.id).toBe("s64");
    expect(r?.fits).toBe(false);
  });

  test("baseConfiguration prefers the flagged base unit", () => {
    expect(baseConfiguration(accel)?.id).toBe("s1");
  });
});

describe("cheapestCost", () => {
  test("returns the lowest priced provider", () => {
    const cost = cheapestCost([
      { model: "per-gpu-hour", amountUSD: 3.85, provider: "nebius", source: cite() },
      { model: "per-gpu-hour", amountUSD: 2.69, provider: "runpod", source: cite() },
    ]);
    expect(cost?.amountUSD).toBe(2.69);
    expect(cost?.provider).toBe("runpod");
  });

  test("handles unpriced entries (e.g. capacity-blocks-only)", () => {
    const cost = cheapestCost([
      { model: "unknown", note: "Capacity Blocks only.", source: cite() },
    ]);
    expect(cost?.amountUSD).toBeUndefined();
    expect(cost?.note).toContain("Capacity Blocks");
  });
});

describe("safeContextTokens", () => {
  test("more chips allow a longer safe context", () => {
    const base = {
      weightsBytes: 10e9,
      kvBytesPerToken: 1e6,
      overheadFraction: 0.2,
      usableBytesPerChip: 40 * GIB,
    };
    const one = safeContextTokens({ ...base, chips: 1 });
    const four = safeContextTokens({ ...base, chips: 4 });
    expect(four).toBeGreaterThan(one);
    expect(one).toBeGreaterThan(0);
  });

  test("returns 0 when weights already overflow", () => {
    const t = safeContextTokens({
      weightsBytes: 100 * GIB,
      kvBytesPerToken: 1e6,
      overheadFraction: 0.2,
      usableBytesPerChip: 40 * GIB,
      chips: 1,
    });
    expect(t).toBe(0);
  });

  test("clamps to the model max context", () => {
    const t = safeContextTokens({
      weightsBytes: 1e9,
      kvBytesPerToken: 1,
      overheadFraction: 0,
      usableBytesPerChip: 40 * GIB,
      chips: 1,
      maxContext: 8192,
    });
    expect(t).toBe(8192);
  });
});
