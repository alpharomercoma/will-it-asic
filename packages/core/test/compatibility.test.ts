import { describe, expect, test } from "vitest";
import { resolveCompatibility } from "../src/engine/compatibility";
import type { SupportNote } from "../src/schema";
import { cite, makeAccelerator, makeModel } from "./fixtures";

describe("resolveCompatibility — compiler heuristic", () => {
  test("GPUs (CUDA) are treated as supported for any architecture", () => {
    const gpu = makeAccelerator({
      id: "h100-sxm",
      kind: "gpu",
      software: { compiler: "cuda", frameworks: ["pytorch"], source: cite() },
    });
    const exotic = makeModel({ architecture: "SomeBespokeForCausalLM" });
    const r = resolveCompatibility({ model: exotic, accelerator: gpu, mode: "inference" });
    expect(r.compilerSupport).toBe("supported");
  });

  test("ASIC compiler with a well-known architecture is 'likely', never falsely 'supported'", () => {
    const tpu = makeAccelerator({
      software: { compiler: "xla", frameworks: ["jax"], source: cite() },
    });
    const r = resolveCompatibility({ model: makeModel(), accelerator: tpu, mode: "inference" });
    expect(r.compilerSupport).toBe("likely");
  });

  test("ASIC compiler with an unknown architecture is 'unknown' (we do not guess)", () => {
    const tpu = makeAccelerator({
      software: { compiler: "xla", frameworks: ["jax"], source: cite() },
    });
    const r = resolveCompatibility({
      model: makeModel({ architecture: "MysteryNet", id: "acme/mystery" }),
      accelerator: tpu,
      mode: "inference",
    });
    expect(r.compilerSupport).toBe("unknown");
  });

  test("includes the software-stack citation", () => {
    const tpu = makeAccelerator();
    const r = resolveCompatibility({ model: makeModel(), accelerator: tpu, mode: "inference" });
    expect(r.citations.length).toBeGreaterThan(0);
  });
});

describe("resolveCompatibility — curated notes", () => {
  const note: SupportNote = {
    modelPattern: "llama-3",
    acceleratorId: "test-chip",
    mode: "inference",
    status: "known-good",
    summary: "Runs via vLLM on TPU.",
    source: cite({ url: "https://example.com/blog" }),
    asOf: "2025-01-01",
  };

  test("matches a curated note by family pattern and carries it through", () => {
    const r = resolveCompatibility({
      model: makeModel({ id: "meta-llama/Llama-3.1-8B" }),
      accelerator: makeAccelerator(),
      mode: "inference",
      supportNotes: [note],
    });
    expect(r.curated?.status).toBe("known-good");
    expect(r.citations.some((cit) => cit.url.includes("blog"))).toBe(true);
  });

  test("ignores notes for a different accelerator", () => {
    const r = resolveCompatibility({
      model: makeModel(),
      accelerator: makeAccelerator({ id: "other-chip" }),
      mode: "inference",
      supportNotes: [note],
    });
    expect(r.curated).toBeUndefined();
  });

  test("a 'both' note matches either mode", () => {
    const r = resolveCompatibility({
      model: makeModel(),
      accelerator: makeAccelerator(),
      mode: "training",
      supportNotes: [{ ...note, mode: "both" }],
    });
    expect(r.curated?.status).toBe("known-good");
  });

  test("an unsupported curated note is surfaced", () => {
    const r = resolveCompatibility({
      model: makeModel(),
      accelerator: makeAccelerator(),
      mode: "inference",
      supportNotes: [{ ...note, status: "unsupported", summary: "Custom kernels not ported." }],
    });
    expect(r.curated?.status).toBe("unsupported");
  });
});
