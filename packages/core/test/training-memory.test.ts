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

describe("trainingMemory methods", () => {
  test("full fine-tune matches pretrain and the legacy default", () => {
    const legacy = trainingMemory({ model: llama70b, optimizer: "adamw", ...noActivations });
    const full = trainingMemory({
      model: llama70b,
      method: "full-finetune",
      optimizer: "adamw",
      ...noActivations,
    });
    const pre = trainingMemory({
      model: llama70b,
      method: "pretrain",
      optimizer: "adamw",
      ...noActivations,
    });
    expect(full.modelStates).toBe(legacy.modelStates);
    expect(pre.modelStates).toBe(legacy.modelStates);
    expect(full.frozenWeights).toBe(0);
    expect(full.trainableParams).toBe(70_000_000_000);
  });

  test("LoRA freezes the base and trains a tiny fraction", () => {
    const full = trainingMemory({ model: llama70b, optimizer: "adamw", ...noActivations });
    const lora = trainingMemory({
      model: llama70b,
      method: "lora",
      optimizer: "adamw",
      loraRank: 16,
      ...noActivations,
    });
    // base frozen in bf16 (2 B/param)
    expect(lora.frozenWeights).toBe(140_000_000_000);
    // q,k,v,o adapters: 80 layers · 4 · 2 · 16 · 8192
    expect(lora.trainableParams).toBe(80 * 4 * 2 * 16 * 8192);
    expect(lora.trainableParams).toBeLessThan(0.01 * 70_000_000_000);
    // dramatically less total than full Adam
    expect(lora.modelStates).toBeLessThan(0.2 * full.modelStates);
  });

  test("QLoRA quantizes the frozen base to 4-bit", () => {
    const lora = trainingMemory({
      model: llama70b,
      method: "lora",
      optimizer: "adamw",
      loraRank: 16,
      ...noActivations,
    });
    const qlora = trainingMemory({
      model: llama70b,
      method: "qlora",
      optimizer: "adamw",
      loraRank: 16,
      ...noActivations,
    });
    expect(qlora.frozenWeights).toBe(70_000_000_000 * 0.5); // NF4 ~0.5 B/param
    expect(qlora.modelStates).toBeLessThan(lora.modelStates);
  });

  test("QLoRA 65B model states fit on a single 48 GB accelerator", () => {
    const llama65b: ModelSpec = { ...llama70b, paramsB: 65 };
    const r = trainingMemory({
      model: llama65b,
      method: "qlora",
      optimizer: "adamw",
      loraRank: 16,
      batchSize: 1,
      seqLen: 512,
      activationCheckpointing: true,
    });
    expect(r.frozenWeights).toBe(32_500_000_000);
    expect(r.modelStates).toBeLessThan(48 * 1024 ** 3);
  });

  test("unknown dims fall back to an estimated trainable fraction", () => {
    const bare: ModelSpec = { id: "x/y", paramsB: 13, dtype: "bf16" };
    const lora = trainingMemory({
      model: bare,
      method: "lora",
      optimizer: "adamw",
      ...noActivations,
    });
    expect(lora.trainableEstimated).toBe(true);
    expect(lora.trainableParams).toBeCloseTo(13e9 * 0.01, 0);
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
