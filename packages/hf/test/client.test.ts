import { describe, expect, test, vi } from "vitest";
import { fetchModelSpec } from "../src/client";
import { GatedRepoError, RateLimitedError, RepoNotFoundError } from "../src/errors";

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

function fakeFetch(routes: Record<string, { status?: number; body?: unknown }>) {
  return vi.fn(async (input: RequestInfo | URL, _init?: RequestInit) => {
    const u = typeof input === "string" ? input : input instanceof URL ? input.href : String(input);
    for (const [key, val] of Object.entries(routes)) {
      if (u.includes(key)) {
        return new Response(val.body === undefined ? "" : JSON.stringify(val.body), {
          status: val.status ?? 200,
        });
      }
    }
    return new Response("", { status: 404 });
  });
}

describe("fetchModelSpec", () => {
  test("fetches model info + config and returns a ModelSpec", async () => {
    const fetchImpl = fakeFetch({
      "/api/models/meta-llama/Llama-3.1-70B": { body: { safetensors: { total: 70_553_706_496 } } },
      "/resolve/main/config.json": { body: llamaConfig },
    });
    const spec = await fetchModelSpec("meta-llama/Llama-3.1-70B", { fetchImpl });
    expect(spec.paramsB).toBeCloseTo(70.55, 1);
    expect(spec.numLayers).toBe(80);
    expect(spec.dtype).toBe("bf16");
  });

  test("rejects malformed repo ids and revisions without fetching", async () => {
    const fetchImpl = vi.fn(async () => new Response("{}", { status: 200 }));
    for (const bad of ["../secrets", "a/b/c", "foo bar", "x?y=1", "a/b%2fc", ".."]) {
      await expect(fetchModelSpec(bad, { fetchImpl })).rejects.toBeInstanceOf(RepoNotFoundError);
    }
    await expect(
      fetchModelSpec("valid/name", { revision: "../evil", fetchImpl }),
    ).rejects.toBeInstanceOf(RepoNotFoundError);
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  test("works even when config.json is missing, using the API param count", async () => {
    const fetchImpl = fakeFetch({
      "/api/models/acme/headless": { body: { safetensors: { total: 7_000_000_000 } } },
      // no config route -> 404
    });
    const spec = await fetchModelSpec("acme/headless", { fetchImpl });
    expect(spec.paramsB).toBeCloseTo(7, 2);
  });

  test("maps 404 to RepoNotFoundError", async () => {
    const fetchImpl = fakeFetch({ "/api/models/nope/nope": { status: 404 } });
    await expect(fetchModelSpec("nope/nope", { fetchImpl })).rejects.toBeInstanceOf(
      RepoNotFoundError,
    );
  });

  test("maps 401/403 to GatedRepoError", async () => {
    const fetchImpl = fakeFetch({ "/api/models/meta/gated": { status: 401 } });
    await expect(fetchModelSpec("meta/gated", { fetchImpl })).rejects.toBeInstanceOf(
      GatedRepoError,
    );
  });

  test("maps 429 to RateLimitedError", async () => {
    const fetchImpl = fakeFetch({ "/api/models/x/y": { status: 429 } });
    await expect(fetchModelSpec("x/y", { fetchImpl })).rejects.toBeInstanceOf(RateLimitedError);
  });

  test("sends a bearer token when provided", async () => {
    const fetchImpl = fakeFetch({
      "/api/models/meta/gated": { body: { safetensors: { total: 8e9 } } },
      "/resolve/main/config.json": { body: llamaConfig },
    });
    await fetchModelSpec("meta/gated", { fetchImpl, token: "hf_secret" });
    const init = fetchImpl.mock.calls[0]?.[1] as RequestInit | undefined;
    const headers = new Headers(init?.headers);
    expect(headers.get("authorization")).toBe("Bearer hf_secret");
  });
});
