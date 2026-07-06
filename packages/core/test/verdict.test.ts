import { describe, expect, test } from "vitest";
import { evaluate } from "../src/engine/verdict";
import type { Configuration, SupportNote, TechniqueSupportNote } from "../src/schema";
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

describe("evaluate — techniques + configurations", () => {
  const qloraNote: TechniqueSupportNote = {
    technique: "qlora",
    target: "tpu",
    mode: "training",
    status: "unsupported",
    summary: "bitsandbytes 4-bit kernels are CUDA-only.",
    nativeAlternative: "AQT int8 + MaxText LoRA",
    source: cite(),
    asOf: "2026-06-01",
  };

  test("QLoRA on a TPU is UNSUPPORTED with a native alternative", () => {
    const r = evaluate({
      model: makeModel({ paramsB: 8 }),
      accelerator: makeAccelerator({ family: "TPU" }),
      mode: "training",
      method: "qlora",
      techniqueSupportNotes: [qloraNote],
    });
    expect(r.verdict).toBe("UNSUPPORTED");
    expect(r.nativeAlternative).toContain("AQT");
    expect(r.reasons.some((x) => x.includes("native path"))).toBe(true);
  });

  test("QLoRA on a CUDA GPU is unaffected by the TPU note", () => {
    const gpu = makeAccelerator({
      id: "h100-sxm",
      family: "Hopper",
      vendor: "nvidia",
      kind: "gpu",
      software: { compiler: "cuda", frameworks: ["pytorch"], source: cite() },
    });
    const r = evaluate({
      model: makeModel({ paramsB: 8 }),
      accelerator: gpu,
      mode: "training",
      method: "qlora",
      techniqueSupportNotes: [qloraNote],
    });
    expect(r.verdict).not.toBe("UNSUPPORTED");
  });

  test("recommends the smallest configuration that fits", () => {
    const configs: Configuration[] = [
      {
        id: "host-1",
        name: "1 chip",
        chips: { value: 1, source: cite() },
        isBaseUnit: true,
        pricing: [{ model: "per-chip-hour", amountUSD: 2, per: "chip-hr", source: cite() }],
        source: cite(),
      },
      {
        id: "host-8",
        name: "8 chips",
        chips: { value: 8, source: cite() },
        source: cite(),
      },
    ];
    const accel = makeAccelerator({
      memory: {
        capacityGiB: { value: 16, source: cite() },
        type: { value: "HBM", source: cite() },
      },
      scale: { scaleUnitName: "pod", chipsPerScaleUnit: { value: 256, source: cite() } },
      configurations: configs,
    });
    // 70B bf16 inference needs several 16 GiB chips -> the 8-chip host.
    const r = evaluate({
      model: makeModel({ paramsB: 70 }),
      accelerator: accel,
      mode: "inference",
    });
    expect(r.recommendedConfiguration?.id).toBe("host-8");
    expect(r.chipsNeeded).toBeGreaterThan(1);
  });

  test("inference reports a safe context and tensor-parallel raises chip count", () => {
    const accel = makeAccelerator();
    const base = evaluate({
      model: makeModel({ paramsB: 8 }),
      accelerator: accel,
      mode: "inference",
    });
    expect(base.safeContext).toBeGreaterThan(0);
    const tp = evaluate({
      model: makeModel({ paramsB: 8 }),
      accelerator: accel,
      mode: "inference",
      tensorParallel: 4,
    });
    expect(tp.chipsNeeded).toBe(4);
  });
});

describe("evaluate — size-driven fit (selecting a configuration changes the output)", () => {
  const sizes: Configuration[] = [
    {
      id: "s1",
      name: "1 chip",
      chips: { value: 1, source: cite() },
      isBaseUnit: true,
      pricing: [{ model: "per-chip-hour", amountUSD: 2, per: "chip-hr", source: cite() }],
      source: cite(),
    },
    {
      id: "s16",
      name: "16 chips",
      chips: { value: 16, source: cite() },
      source: cite(),
    },
    {
      id: "s64",
      name: "64 chips",
      chips: { value: 64, source: cite() },
      pricing: [{ model: "per-chip-hour", amountUSD: 1.5, per: "chip-hr", source: cite() }],
      source: cite(),
    },
  ];

  function smallChipAccel() {
    return makeAccelerator({
      memory: {
        capacityGiB: { value: 16, source: cite() },
        type: { value: "HBM", source: cite() },
      },
      scale: { scaleUnitName: "pod", chipsPerScaleUnit: { value: 256, source: cite() } },
      configurations: sizes,
    });
  }

  test("selecting a too-small size is WONT_FIT for that size but still recommends a fitting one", () => {
    const r = evaluate({
      model: makeModel({ paramsB: 70 }),
      accelerator: smallChipAccel(),
      mode: "inference",
      configurationId: "s1",
    });
    expect(r.verdict).toBe("WONT_FIT");
    expect(r.selectedConfiguration?.id).toBe("s1");
    expect(r.selectedConfiguration?.fits).toBe(false);
    expect(r.selectedConfiguration?.occupancyFraction).toBeGreaterThan(1);
    expect(r.recommendedConfiguration?.fits).toBe(true);
    expect(r.recommendedConfiguration?.id).not.toBe("s1");
  });

  test("selecting a large enough size flips the same model to RUNS", () => {
    const r = evaluate({
      model: makeModel({ paramsB: 70 }),
      accelerator: smallChipAccel(),
      mode: "inference",
      configurationId: "s64",
    });
    expect(r.verdict).not.toBe("WONT_FIT");
    expect(r.selectedConfiguration?.fits).toBe(true);
    expect(r.selectedConfiguration?.occupancyFraction).toBeLessThan(1);
    expect(r.effectiveChips).toBe(64);
  });

  test("per-chip occupancy falls as the selected size grows", () => {
    const accel = smallChipAccel();
    const mid = evaluate({
      model: makeModel({ paramsB: 70 }),
      accelerator: accel,
      mode: "inference",
      configurationId: "s16",
    });
    const big = evaluate({
      model: makeModel({ paramsB: 70 }),
      accelerator: accel,
      mode: "inference",
      configurationId: "s64",
    });
    expect(big.selectedConfiguration?.occupancyFraction).toBeLessThan(
      mid.selectedConfiguration?.occupancyFraction ?? Number.POSITIVE_INFINITY,
    );
  });

  test("safe context grows with the selected size (inference)", () => {
    const accel = smallChipAccel();
    const model = makeModel({ paramsB: 4, maxContext: 100_000_000 });
    const one = evaluate({ model, accelerator: accel, mode: "inference", configurationId: "s1" });
    const many = evaluate({ model, accelerator: accel, mode: "inference", configurationId: "s64" });
    expect(one.selectedConfiguration?.safeContext).toBeGreaterThan(0);
    expect(many.selectedConfiguration?.safeContext ?? 0).toBeGreaterThan(
      one.selectedConfiguration?.safeContext ?? 0,
    );
  });

  test("cost reflects the selected size's cheapest provider", () => {
    const r = evaluate({
      model: makeModel({ paramsB: 8 }),
      accelerator: smallChipAccel(),
      mode: "inference",
      configurationId: "s64",
    });
    expect(r.selectedConfiguration?.cost?.amountUSD).toBe(1.5);
  });

  test("with no explicit size, the headline reflects chips-needed and still recommends a rentable size", () => {
    // 8B needs >1 of these 16 GiB chips. The headline chip count is the honest
    // minimum (chipsNeeded) so it reads the same everywhere; the smallest rentable
    // slice that holds it (s16) is surfaced separately as the recommendation.
    const r = evaluate({
      model: makeModel({ paramsB: 8 }),
      accelerator: smallChipAccel(),
      mode: "inference",
    });
    expect(r.effectiveChips).toBe(r.chipsNeeded);
    expect(r.chipsNeeded).toBeGreaterThan(1);
    expect(r.occupancyFraction).toBeGreaterThan(0);
    expect(r.occupancyFraction).toBeLessThanOrEqual(1);
    expect(r.recommendedConfiguration?.id).toBe("s16");
    expect(r.recommendedConfiguration?.fits).toBe(true);
    expect(r.verdict).not.toBe("WONT_FIT");
  });

  test("without configurations, occupancy and effective chips reflect chipsNeeded", () => {
    const r = evaluate({
      model: makeModel({ paramsB: 8 }),
      accelerator: makeAccelerator(),
      mode: "inference",
    });
    expect(r.effectiveChips).toBe(r.chipsNeeded);
    expect(r.occupancyFraction).toBeGreaterThan(0);
    expect(r.occupancyFraction).toBeLessThanOrEqual(1);
  });
});
