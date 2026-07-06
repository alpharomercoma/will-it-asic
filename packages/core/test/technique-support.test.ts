import { describe, expect, test } from "vitest";
import { resolveTechniqueSupport } from "../src/engine/technique-support";
import type { TechniqueSupportNote } from "../src/schema";
import { cite, makeAccelerator } from "./fixtures";

const qloraUnsupportedOnTpu: TechniqueSupportNote = {
  technique: "qlora",
  target: "tpu",
  mode: "training",
  status: "unsupported",
  summary: "bitsandbytes 4-bit NF4 kernels are CUDA-only; not available on XLA/TPU.",
  nativeAlternative: "AQT int8 quantization with MaxText/JAX LoRA",
  source: cite(),
  asOf: "2026-06-01",
};

describe("resolveTechniqueSupport", () => {
  test("matches by family and reports the native alternative", () => {
    const tpu = makeAccelerator({ family: "TPU" });
    const r = resolveTechniqueSupport({
      techniques: ["qlora"],
      accelerator: tpu,
      mode: "training",
      notes: [qloraUnsupportedOnTpu],
    });
    expect(r.status).toBe("unsupported");
    expect(r.nativeAlternative).toContain("AQT");
    expect(r.citations.length).toBe(1);
  });

  test("returns unknown when no note matches the chip", () => {
    const gpu = makeAccelerator({ family: "Hopper", vendor: "nvidia", kind: "gpu" });
    const r = resolveTechniqueSupport({
      techniques: ["qlora"],
      accelerator: gpu,
      mode: "training",
      notes: [qloraUnsupportedOnTpu],
    });
    expect(r.status).toBe("unknown");
    expect(r.matched.length).toBe(0);
  });

  test("respects mode (inference note ignored for training)", () => {
    const note: TechniqueSupportNote = { ...qloraUnsupportedOnTpu, mode: "inference" };
    const tpu = makeAccelerator({ family: "TPU" });
    const r = resolveTechniqueSupport({
      techniques: ["qlora"],
      accelerator: tpu,
      mode: "training",
      notes: [note],
    });
    expect(r.status).toBe("unknown");
  });

  test("takes the most severe of several matched notes", () => {
    const ok: TechniqueSupportNote = {
      technique: "int4",
      target: "tpu",
      mode: "inference",
      status: "known-issues",
      summary: "Works via AQT with caveats.",
      source: cite(),
      asOf: "2026-06-01",
    };
    const bad: TechniqueSupportNote = {
      technique: "int4",
      target: "tpu-v5e",
      mode: "inference",
      status: "unsupported",
      summary: "No GPTQ/AWQ kernel on this generation.",
      nativeAlternative: "int8",
      source: cite(),
      asOf: "2026-06-01",
    };
    const tpu = makeAccelerator({ id: "tpu-v5e", family: "TPU" });
    const r = resolveTechniqueSupport({
      techniques: ["int4"],
      accelerator: tpu,
      mode: "inference",
      notes: [ok, bad],
    });
    expect(r.status).toBe("unsupported");
    expect(r.nativeAlternative).toBe("int8");
  });
});
