import { describe, expect, test } from "vitest";
import { GIB } from "../src/engine/dtype";
import { solveSharding } from "../src/engine/sharding";

describe("solveSharding", () => {
  test("a model that fits on one chip needs one chip", () => {
    const r = solveSharding({
      shardableBytes: 50 * GIB,
      replicatedBytes: 0,
      capacityGiB: 80,
      usableFraction: 1,
      maxChips: 8,
    });
    expect(r.chipsNeeded).toBe(1);
    expect(r.fitsOnOne).toBe(true);
    expect(r.fits).toBe(true);
    expect(r.headroomBytes).toBeGreaterThan(0);
  });

  test("a model larger than one chip is sharded across the minimum number", () => {
    const r = solveSharding({
      shardableBytes: 100 * GIB,
      replicatedBytes: 0,
      capacityGiB: 80,
      usableFraction: 1,
      maxChips: 8,
    });
    expect(r.chipsNeeded).toBe(2); // ceil(100/80)
    expect(r.fitsOnOne).toBe(false);
    expect(r.fits).toBe(true);
  });

  test("usableFraction reserves headroom and can force more chips", () => {
    const full = solveSharding({
      shardableBytes: 75 * GIB,
      replicatedBytes: 0,
      capacityGiB: 80,
      usableFraction: 1,
      maxChips: 8,
    });
    const reserved = solveSharding({
      shardableBytes: 75 * GIB,
      replicatedBytes: 0,
      capacityGiB: 80,
      usableFraction: 0.9, // usable = 72 GiB < 75 GiB
      maxChips: 8,
    });
    expect(full.chipsNeeded).toBe(1);
    expect(reserved.chipsNeeded).toBe(2);
  });

  test("replicated bytes that exceed one chip can never fit", () => {
    const r = solveSharding({
      shardableBytes: 10 * GIB,
      replicatedBytes: 90 * GIB, // bigger than usable on its own
      capacityGiB: 80,
      usableFraction: 1,
      maxChips: 64,
    });
    expect(r.fits).toBe(false);
    expect(r.chipsNeeded).toBe(Number.POSITIVE_INFINITY);
  });

  test("does not fit when more chips are needed than the system has", () => {
    const r = solveSharding({
      shardableBytes: 10_000 * GIB,
      replicatedBytes: 0,
      capacityGiB: 80,
      usableFraction: 1,
      maxChips: 8,
    });
    expect(r.fits).toBe(false);
    expect(r.chipsNeeded).toBeGreaterThan(8);
  });

  test("sharded model states divide across chips while replicated activations stay", () => {
    // modelStates 1260 GiB sharded, 40 GiB activations replicated per chip, 80 GiB chips.
    const r = solveSharding({
      shardableBytes: 1260 * GIB,
      replicatedBytes: 40 * GIB,
      capacityGiB: 80,
      usableFraction: 1,
      maxChips: 256,
    });
    // usable per chip after activations = 40 GiB -> ceil(1260/40) = 32 chips
    expect(r.chipsNeeded).toBe(32);
    expect(r.fits).toBe(true);
  });
});
