import { describe, expect, test } from "vitest";
import { inferenceMemory, kvCacheBytes, weightsBytes } from "../src/engine/memory/inference";
import type { ModelSpec } from "../src/schema/model-spec";

describe("weightsBytes", () => {
  test("Llama-3-70B in bf16 is 140 GB (140e9 bytes)", () => {
    expect(weightsBytes(70, "bf16")).toBe(140_000_000_000);
  });

  test("7B in fp16 is 14e9 bytes", () => {
    expect(weightsBytes(7, "fp16")).toBe(14_000_000_000);
  });

  test("int8 halves the bf16 footprint", () => {
    expect(weightsBytes(70, "int8")).toBe(70_000_000_000);
  });
});

describe("kvCacheBytes", () => {
  test("computes K+V across layers with GQA head counts", () => {
    // 70B-style: 80 layers, 8 KV heads (GQA), headDim 128, 8192 ctx, batch 1, bf16
    const bytes = kvCacheBytes({
      batchSize: 1,
      seqLen: 8192,
      numLayers: 80,
      numKVHeads: 8,
      headDim: 128,
      dtype: "bf16",
    });
    expect(bytes).toBe(2_684_354_560);
  });

  test("scales linearly with sequence length", () => {
    const base = {
      batchSize: 1,
      numLayers: 80,
      numKVHeads: 8,
      headDim: 128,
      dtype: "bf16" as const,
    };
    expect(kvCacheBytes({ ...base, seqLen: 16384 })).toBe(
      2 * kvCacheBytes({ ...base, seqLen: 8192 }),
    );
  });

  test("scales linearly with batch size", () => {
    const base = {
      seqLen: 8192,
      numLayers: 80,
      numKVHeads: 8,
      headDim: 128,
      dtype: "bf16" as const,
    };
    expect(kvCacheBytes({ ...base, batchSize: 4 })).toBe(
      4 * kvCacheBytes({ ...base, batchSize: 1 }),
    );
  });
});

const llama70b: ModelSpec = {
  id: "meta-llama/Llama-3.1-70B",
  paramsB: 70,
  dtype: "bf16",
  hiddenSize: 8192,
  numLayers: 80,
  numAttentionHeads: 64,
  numKeyValueHeads: 8,
  headDim: 128,
  maxContext: 131072,
};

describe("inferenceMemory", () => {
  test("total is weights + kv + overhead", () => {
    const r = inferenceMemory({
      model: llama70b,
      batchSize: 1,
      seqLen: 8192,
      frameworkOverhead: 0.2,
    });
    expect(r.weights).toBe(140_000_000_000);
    expect(r.kvCache).toBe(2_684_354_560);
    expect(r.overhead).toBeCloseTo(0.2 * (r.weights + r.kvCache), 0);
    expect(r.total).toBeCloseTo(r.weights + r.kvCache + r.overhead, 0);
  });

  test("zero overhead factor yields total = weights + kv", () => {
    const r = inferenceMemory({
      model: llama70b,
      batchSize: 1,
      seqLen: 8192,
      frameworkOverhead: 0,
    });
    expect(r.total).toBe(r.weights + r.kvCache);
  });

  test("derives headDim from hidden/heads when not given", () => {
    const noHeadDim: ModelSpec = { ...llama70b, headDim: undefined };
    const r = inferenceMemory({
      model: noHeadDim,
      batchSize: 1,
      seqLen: 8192,
      frameworkOverhead: 0,
    });
    // hidden 8192 / 64 heads = 128 head dim -> same KV as explicit headDim
    expect(r.kvCache).toBe(2_684_354_560);
  });

  test("longer context never decreases total memory", () => {
    const short = inferenceMemory({ model: llama70b, batchSize: 1, seqLen: 4096 });
    const long = inferenceMemory({ model: llama70b, batchSize: 1, seqLen: 32768 });
    expect(long.total).toBeGreaterThan(short.total);
  });
});
