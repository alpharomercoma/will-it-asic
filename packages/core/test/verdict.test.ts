import { describe, expect, test } from "vitest";
import { evaluate } from "../src/engine/verdict";
import type { SupportNote } from "../src/schema";
import { cite, makeAccelerator, makeModel } from "./fixtures";

describe("evaluate — happy paths", () => {
  test("small model on a GPU with room to spare RUNS", () => {
    const gpu = makeAccelerator({
      id: "h100-sxm",
      kind: "gpu",
      software: { compiler: "cuda", frameworks: ["pytorch"], source: cite() },
    });
    const r = evaluate({ model: makeModel({ paramsB: 8 }), accelerator: gpu, mode: "inference" });
    expect(r.verdict).toBe("RUNS");
    expect(r.chipsNeeded).toBe(1);
  });

  test("well-known architecture on an ASIC with room RUNS", () => {
    const r = evaluate({
      model: makeModel({ paramsB: 8 }),
      accelerator: makeAccelerator(),
      mode: "inference",
    });
    expect(r.verdict).toBe("RUNS");
  });
});

describe("evaluate — precedence", () => {
  test("an unsupported curated note forces UNSUPPORTED even if it fits", () => {
    const note: SupportNote = {
      modelPattern: "llama",
      acceleratorId: "test-chip",
      mode: "both",
      status: "unsupported",
      summary: "Custom kernels not ported to this compiler.",
      source: cite(),
      asOf: "2025-01-01",
    };
    const r = evaluate({
      model: makeModel({ paramsB: 8 }),
      accelerator: makeAccelerator(),
      mode: "inference",
      supportNotes: [note],
    });
    expect(r.verdict).toBe("UNSUPPORTED");
  });

  test("training on an inference-only chip is UNSUPPORTED", () => {
    const inferenceOnly = makeAccelerator({ id: "inf-only", workloads: ["inference"] });
    const r = evaluate({
      model: makeModel({ paramsB: 8 }),
      accelerator: inferenceOnly,
      mode: "training",
    });
    expect(r.verdict).toBe("UNSUPPORTED");
  });

  test("a model too big for the whole system WON'T FIT", () => {
    const small = makeAccelerator({
      memory: {
        capacityGiB: { value: 16, source: cite() },
        type: { value: "HBM2", source: cite() },
        bandwidthGBs: { value: 800, source: cite() },
      },
      scale: { scaleUnitName: "host", chipsPerScaleUnit: { value: 8, source: cite() } },
    });
    const r = evaluate({
      model: makeModel({ paramsB: 2000 }),
      accelerator: small,
      mode: "inference",
    });
    expect(r.verdict).toBe("WONT_FIT");
    expect(r.chipsNeeded).toBeGreaterThan(8);
  });

  test("WON'T FIT beats UNKNOWN when an unknown-arch model also overflows", () => {
    const small = makeAccelerator({
      memory: {
        capacityGiB: { value: 16, source: cite() },
        type: { value: "HBM2", source: cite() },
        bandwidthGBs: { value: 800, source: cite() },
      },
      scale: { scaleUnitName: "host", chipsPerScaleUnit: { value: 2, source: cite() } },
    });
    const r = evaluate({
      model: makeModel({ paramsB: 500, architecture: "MysteryNet", id: "acme/mystery" }),
      accelerator: small,
      mode: "inference",
    });
    expect(r.verdict).toBe("WONT_FIT");
  });

  test("fits but unknown architecture on an ASIC is UNKNOWN", () => {
    const r = evaluate({
      model: makeModel({ paramsB: 8, architecture: "MysteryNet", id: "acme/mystery" }),
      accelerator: makeAccelerator(),
      mode: "inference",
    });
    expect(r.verdict).toBe("UNKNOWN");
  });

  test("known-issues curated note yields TIGHT", () => {
    const note: SupportNote = {
      modelPattern: "llama",
      acceleratorId: "test-chip",
      mode: "both",
      status: "known-issues",
      summary: "Works but needs a patched attention kernel.",
      source: cite(),
      asOf: "2025-01-01",
    };
    const r = evaluate({
      model: makeModel({ paramsB: 8 }),
      accelerator: makeAccelerator(),
      mode: "inference",
      supportNotes: [note],
    });
    expect(r.verdict).toBe("TIGHT");
  });

  test("low memory headroom yields TIGHT", () => {
    // 41B bf16 ≈ 76.4 GiB of weights on an 80 GiB chip (usableFraction 1) -> ~4% headroom.
    const r = evaluate({
      model: makeModel({ paramsB: 41 }),
      accelerator: makeAccelerator(),
      mode: "inference",
      seqLen: 128,
      usableFraction: 1,
      frameworkOverhead: 0,
    });
    expect(r.verdict).toBe("TIGHT");
    expect(r.chipsNeeded).toBe(1);
  });
});

describe("evaluate — result shape", () => {
  test("reports breakdown, sharding, reasons, and aggregated citations", () => {
    const r = evaluate({
      model: makeModel({ paramsB: 8 }),
      accelerator: makeAccelerator(),
      mode: "inference",
    });
    expect(r.memory.totalBytes).toBeGreaterThan(0);
    expect(r.sharding.chipsNeeded).toBeGreaterThanOrEqual(1);
    expect(r.reasons.length).toBeGreaterThan(0);
    expect(r.citations.length).toBeGreaterThan(0);
    expect(r.acceleratorId).toBe("test-chip");
  });

  test("training needs more chips than inference for the same model", () => {
    const big = makeAccelerator();
    const model = makeModel({ paramsB: 70 });
    const inf = evaluate({ model, accelerator: big, mode: "inference" });
    const train = evaluate({ model, accelerator: big, mode: "training" });
    expect(train.chipsNeeded).toBeGreaterThan(inf.chipsNeeded);
  });
});
