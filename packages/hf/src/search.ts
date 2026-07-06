import { type FetchOptions, HF_BASE_URL } from "./client";
import { HfNetworkError, RateLimitedError } from "./errors";

export interface ModelSearchResult {
  id: string;
  downloads?: number;
  likes?: number;
  pipelineTag?: string;
}

export interface SearchOptions extends FetchOptions {
  limit?: number;
  /** Restrict to a pipeline tag, e.g. "text-generation". */
  pipelineTag?: string;
}

/**
 * Typeahead search over the Hugging Face Hub. Returns the top models for a query,
 * ranked by downloads, to power the calculator's model autocomplete. There is no
 * dedicated autocomplete endpoint — the public `/api/models?search=` list serves
 * that role. Returns an empty array for an empty query.
 */
export async function searchModels(
  query: string,
  opts: SearchOptions = {},
): Promise<ModelSearchResult[]> {
  const q = query.trim();
  if (!q) return [];

  const base = opts.baseUrl ?? HF_BASE_URL;
  const impl = opts.fetchImpl ?? fetch;
  const params = new URLSearchParams({
    search: q,
    limit: String(opts.limit ?? 10),
    sort: "downloads",
    direction: "-1",
  });
  if (opts.pipelineTag) params.set("filter", opts.pipelineTag);
  const url = `${base}/api/models?${params.toString()}`;

  let res: Response;
  try {
    res = await impl(url, {
      headers: opts.token ? { Authorization: `Bearer ${opts.token}` } : undefined,
    });
  } catch {
    throw new HfNetworkError("Could not reach the Hugging Face Hub.");
  }
  if (res.status === 429) throw new RateLimitedError();
  if (!res.ok) throw new HfNetworkError(`Hub returned HTTP ${res.status} for model search`);

  const data = (await res.json()) as Array<Record<string, unknown>>;
  return data
    .map((m) => ({
      id: String(m.id ?? m.modelId ?? ""),
      downloads: typeof m.downloads === "number" ? m.downloads : undefined,
      likes: typeof m.likes === "number" ? m.likes : undefined,
      pipelineTag: typeof m.pipeline_tag === "string" ? m.pipeline_tag : undefined,
    }))
    .filter((m) => m.id.length > 0);
}
