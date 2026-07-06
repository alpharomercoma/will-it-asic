import { describe, expect, test, vi } from "vitest";
import { RateLimitedError } from "../src/errors";
import { searchModels } from "../src/search";

const sampleResults = [
  {
    id: "meta-llama/Llama-3.1-8B",
    downloads: 5_000_000,
    likes: 2000,
    pipeline_tag: "text-generation",
  },
  {
    id: "mistralai/Mistral-7B-v0.3",
    downloads: 3_000_000,
    likes: 1500,
    pipeline_tag: "text-generation",
  },
];

describe("searchModels", () => {
  test("returns mapped results for a query", async () => {
    const fetchImpl = vi.fn(
      async () => new Response(JSON.stringify(sampleResults), { status: 200 }),
    );
    const r = await searchModels("llama", { fetchImpl });
    expect(r).toHaveLength(2);
    expect(r[0]?.id).toBe("meta-llama/Llama-3.1-8B");
    expect(r[0]?.downloads).toBe(5_000_000);
    expect(r[0]?.pipelineTag).toBe("text-generation");
  });

  test("sends search, limit, and sort params", async () => {
    const fetchImpl = vi.fn(async (_url: RequestInfo | URL) => new Response("[]", { status: 200 }));
    await searchModels("qwen", { fetchImpl, limit: 5, pipelineTag: "text-generation" });
    const url = String(fetchImpl.mock.calls[0]?.[0]);
    expect(url).toContain("search=qwen");
    expect(url).toContain("limit=5");
    expect(url).toContain("sort=downloads");
    expect(url).toContain("filter=text-generation");
  });

  test("returns [] for an empty query without calling the network", async () => {
    const fetchImpl = vi.fn(async () => new Response("[]", { status: 200 }));
    const r = await searchModels("   ", { fetchImpl });
    expect(r).toEqual([]);
    expect(fetchImpl).not.toHaveBeenCalled();
  });

  test("maps 429 to RateLimitedError", async () => {
    const fetchImpl = vi.fn(async () => new Response("", { status: 429 }));
    await expect(searchModels("llama", { fetchImpl })).rejects.toBeInstanceOf(RateLimitedError);
  });
});
