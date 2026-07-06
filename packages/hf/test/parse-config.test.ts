import { describe, expect, test } from "vitest";
import { deriveModelSpec } from "../src/parse-config";

const llamaConfig = {
  architectures: ["LlamaForCausalLM"],
  hidden_size: 8192,
  num_hidden_layers: 80,
  num_attention_heads: 64,
  num_key_value_heads: 8,
  max_position_embeddings: 131072,
  vocab_size: 128256,
  torch_dtype: "bfloat16",
};

describe("deriveModelSpec", () => {
  test("reads exact param count from the model-info API", () => {
    const spec = deriveModelSpec({
      repoId: "meta-llama/Llama-3.1-70B",
      config: llamaConfig,
      modelInfo: { safetensors: { total: 70_553_706_496 } },
    });
    expect(spec.paramsB).toBeCloseTo(70.55, 1);
    expect(spec.paramsEstimated).toBeFalsy();
    expect(spec.dtype).toBe("bf16");
    expect(spec.architecture).toBe("LlamaForCausalLM");
    expect(spec.numLayers).toBe(80);
    expect(spec.numKeyValueHeads).toBe(8);
    expect(spec.maxContext).toBe(131072);
    expect(spec.source).toBe("hf-auto");
  });

  test("maps torch_dtype variants", () => {
    expect(
      deriveModelSpec({
        repoId: "x",
        config: { ...llamaConfig, torch_dtype: "float16" },
        modelInfo: { safetensors: { total: 1e9 } },
      }).dtype,
    ).toBe("fp16");
    expect(
      deriveModelSpec({
        repoId: "x",
        config: { ...llamaConfig, torch_dtype: "float32" },
        modelInfo: { safetensors: { total: 1e9 } },
      }).dtype,
    ).toBe("fp32");
  });

  test("falls back to summing per-dtype parameter counts", () => {
    const spec = deriveModelSpec({
      repoId: "x",
      config: llamaConfig,
      modelInfo: { safetensors: { parameters: { BF16: 7_000_000_000, F32: 500_000_000 } } },
    });
    expect(spec.paramsB).toBeCloseTo(7.5, 3);
  });

  test("derives params from the safetensors index total_size when API count is absent", () => {
    // 7B bf16 -> 14e9 bytes
    const spec = deriveModelSpec({
      repoId: "x",
      config: llamaConfig,
      safetensorsIndex: { metadata: { total_size: 14_000_000_000 } },
    });
    expect(spec.paramsB).toBeCloseTo(7, 2);
    expect(spec.paramsEstimated).toBeFalsy();
  });

  test("estimates params from config dims as a last resort and flags it", () => {
    const spec = deriveModelSpec({ repoId: "x", config: llamaConfig });
    expect(spec.paramsB).toBeGreaterThan(40); // ~70B-class shape
    expect(spec.paramsEstimated).toBe(true);
  });

  test("detects MoE models and derives active params (Mixtral 8x7B ≈ 12.9B)", () => {
    const spec = deriveModelSpec({
      repoId: "mistralai/Mixtral-8x7B",
      config: {
        ...llamaConfig,
        hidden_size: 4096,
        num_hidden_layers: 32,
        intermediate_size: 14336,
        num_local_experts: 8,
        num_experts_per_tok: 2,
      },
      modelInfo: { safetensors: { total: 46_700_000_000 } },
    });
    expect(spec.isMoE).toBe(true);
    expect(spec.paramsB).toBeCloseTo(46.7, 1);
    expect(spec.activeParamsB).toBeCloseTo(12.9, 1);
  });

  test("dense models have no active-param override", () => {
    const spec = deriveModelSpec({
      repoId: "meta-llama/Llama-3.1-70B",
      config: llamaConfig,
      modelInfo: { safetensors: { total: 70_000_000_000 } },
    });
    expect(spec.activeParamsB).toBeUndefined();
  });

  test("throws when there is not enough data to determine size", () => {
    expect(() => deriveModelSpec({ repoId: "x", config: { architectures: ["Foo"] } })).toThrow();
  });

  test("records provenance URLs for the repo", () => {
    const spec = deriveModelSpec({
      repoId: "meta-llama/Llama-3.1-70B",
      config: llamaConfig,
      modelInfo: { safetensors: { total: 70_000_000_000 } },
    });
    expect(
      Object.values(spec.provenance ?? {}).some((u) => u.includes("meta-llama/Llama-3.1-70B")),
    ).toBe(true);
  });
});
