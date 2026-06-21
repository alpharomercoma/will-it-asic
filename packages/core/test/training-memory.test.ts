import { describe, expect, test } from "vitest";
import { trainingMemory } from "../src/engine/memory/training";
import type { ModelSpec } from "../src/schema/model-spec";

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

const noActivations = { batchSize: 1, seqLen: 8192, activationFactor: 0, frameworkOverhead: 0 };

describe("trainingMemory model states", () => {
  test("Adam mixed precision on 70B is ~18 bytes/param = 1.26 TB", () => {
    const r = trainingMemory({ model: llama70b, optimizer: "adam", ...noActivations });
    expect(r.weights).toBe(140_000_000_000); // bf16 working copy
    expect(r.gradients).toBe(280_000_000_000); // fp32 grads
    expect(r.optimizerStates).toBe(840_000_000_000); // fp32 master + Adam m,v
    expect(r.modelStates).toBe(1_260_000_000_000);
    expect(r.total).toBe(1_260_000_000_000);
  });

  test("adamw matches adam", () => {
    const a = trainingMemory({ model: llama70b, optimizer: "adam", ...noActivations });
    const w = trainingMemory({ model: llama70b, optimizer: "adamw", ...noActivations });
    expect(w.modelStates).toBe(a.modelStates);
  });

  test("8-bit Adam shrinks optimizer state vs full Adam", () => {
    const full = trainingMemory({ model: llama70b, optimizer: "adam", ...noActivations });
    const eightBit = trainingMemory({ model: llama70b, optimizer: "adam8bit", ...noActivations });
    expect(eightBit.optimizerStates).toBeLessThan(full.optimizerStates);
    expect(eightBit.optimizerStates).toBe(420_000_000_000);
  });

  test("SGD uses less optimizer state than Adam", () => {
    const adam = trainingMemory({ model: llama70b, optimizer: "adam", ...noActivations });
    const sgd = trainingMemory({ model: llama70b, optimizer: "sgd", ...noActivations });
    expect(sgd.optimizerStates).toBeLessThan(adam.optimizerStates);
  });
});

describe("trainingMemory activations", () => {
  test("scale with batch size", () => {
    const b1 = trainingMemory({ model: llama70b, optimizer: "adam", batchSize: 1, seqLen: 8192 });
    const b4 = trainingMemory({ model: llama70b, optimizer: "adam", batchSize: 4, seqLen: 8192 });
    expect(b4.activations).toBeCloseTo(4 * b1.activations, 0);
  });

  test("activation checkpointing reduces activation memory", () => {
    const off = trainingMemory({ model: llama70b, optimizer: "adam", batchSize: 4, seqLen: 8192 });
    const on = trainingMemory({
      model: llama70b,
      optimizer: "adam",
      batchSize: 4,
      seqLen: 8192,
      activationCheckpointing: true,
    });
    expect(on.activations).toBeLessThan(off.activations);
  });
});

describe("trainingMemory overhead", () => {
  test("overhead is a fraction of model states plus activations", () => {
    const r = trainingMemory({
      model: llama70b,
      optimizer: "adam",
      batchSize: 1,
      seqLen: 8192,
      activationFactor: 0,
      frameworkOverhead: 0.1,
    });
    expect(r.overhead).toBeCloseTo(0.1 * (r.modelStates + r.activations), 0);
    expect(r.total).toBeCloseTo(r.modelStates + r.activations + r.overhead, 0);
  });

  test("training needs much more memory than inference weights alone", () => {
    const r = trainingMemory({ model: llama70b, optimizer: "adam", batchSize: 1, seqLen: 8192 });
    expect(r.total).toBeGreaterThan(140_000_000_000 * 5);
  });
});
