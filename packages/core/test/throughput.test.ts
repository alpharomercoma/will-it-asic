import { describe, expect, test } from "vitest";
import { estimateThroughput } from "../src/engine/throughput";

describe("estimateThroughput", () => {
  const GB = 1e9;

  test("decode is the memory-bandwidth ceiling: bandwidth / bytes-per-token", () => {
    // 1B params at 2 bytes = 2 GB weights, no KV, 2 TB/s bandwidth -> 1000 tok/s.
    const r = estimateThroughput({
      activeParams: 1e9,
      bytesPerWeight: 2,
      kvCacheBytes: 0,
      bandwidthBytesPerSec: 2000 * GB,
    });
    expect(r.decodeTokensPerSec).toBeCloseTo(1000, 0);
    expect(r.bound).toBe("memory");
  });

  test("KV cache lowers the decode ceiling", () => {
    const base = estimateThroughput({
      activeParams: 1e9,
      bytesPerWeight: 2,
      kvCacheBytes: 0,
      bandwidthBytesPerSec: 2000 * GB,
    });
    const withKv = estimateThroughput({
      activeParams: 1e9,
      bytesPerWeight: 2,
      kvCacheBytes: 2 * GB,
      bandwidthBytesPerSec: 2000 * GB,
    });
    expect(withKv.decodeTokensPerSec).toBeLessThan(base.decodeTokensPerSec);
  });

  test("MoE active params raise throughput vs the dense total", () => {
    const dense = estimateThroughput({
      activeParams: 47e9,
      bytesPerWeight: 2,
      kvCacheBytes: 0,
      bandwidthBytesPerSec: 3350 * GB,
    });
    const moe = estimateThroughput({
      activeParams: 13e9,
      bytesPerWeight: 2,
      kvCacheBytes: 0,
      bandwidthBytesPerSec: 3350 * GB,
    });
    expect(moe.decodeTokensPerSec).toBeGreaterThan(dense.decodeTokensPerSec);
  });

  test("reports compute-bound when compute is the tighter limit", () => {
    // Tiny model, huge bandwidth, tiny compute -> compute binds.
    const r = estimateThroughput({
      activeParams: 1e9,
      bytesPerWeight: 2,
      kvCacheBytes: 0,
      bandwidthBytesPerSec: 1e15,
      computeFlopsPerSec: 2e12, // 2 TFLOP/s -> 1000 tok/s compute bound
    });
    expect(r.bound).toBe("compute");
    expect(r.decodeTokensPerSec).toBeCloseTo(1000, 0);
  });

  test("TTFT scales with prompt length and active params", () => {
    const short = estimateThroughput({
      activeParams: 7e9,
      bytesPerWeight: 2,
      kvCacheBytes: 0,
      bandwidthBytesPerSec: 2000 * GB,
      computeFlopsPerSec: 1e15,
      promptTokens: 1000,
    });
    const long = estimateThroughput({
      activeParams: 7e9,
      bytesPerWeight: 2,
      kvCacheBytes: 0,
      bandwidthBytesPerSec: 2000 * GB,
      computeFlopsPerSec: 1e15,
      promptTokens: 4000,
    });
    expect(short.ttftSeconds).toBeGreaterThan(0);
    expect(long.ttftSeconds ?? 0).toBeCloseTo((short.ttftSeconds ?? 0) * 4, 5);
  });

  test("degrades safely with zero bandwidth", () => {
    const r = estimateThroughput({
      activeParams: 1e9,
      bytesPerWeight: 2,
      kvCacheBytes: 0,
      bandwidthBytesPerSec: 0,
    });
    expect(r.decodeTokensPerSec).toBe(0);
    expect(r.ttftSeconds).toBeUndefined();
  });
});
