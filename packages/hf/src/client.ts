import type { ModelSpec } from "@will-it-asic/core";
import { GatedRepoError, HfNetworkError, RateLimitedError, RepoNotFoundError } from "./errors";
import { type RawModelData, deriveModelSpec } from "./parse-config";

export const HF_BASE_URL = "https://huggingface.co";

export interface FetchOptions {
  revision?: string;
  /** HF access token, for gated/private repos. */
  token?: string;
  /** Override the Hub base URL (testing / mirrors). */
  baseUrl?: string;
  /** Inject a fetch implementation (testing). */
  fetchImpl?: typeof fetch;
}

function headers(token?: string): HeadersInit | undefined {
  return token ? { Authorization: `Bearer ${token}` } : undefined;
}

async function request(url: string, opts: FetchOptions): Promise<Response> {
  const impl = opts.fetchImpl ?? fetch;
  try {
    return await impl(url, { headers: headers(opts.token) });
  } catch (err) {
    throw new HfNetworkError(`Failed to reach ${url}: ${(err as Error).message}`);
  }
}

/** Fetch a required JSON document, mapping HTTP status to typed errors. */
async function fetchModelInfo(
  repoId: string,
  opts: FetchOptions,
): Promise<Record<string, unknown>> {
  const base = opts.baseUrl ?? HF_BASE_URL;
  const res = await request(`${base}/api/models/${repoId}`, opts);
  if (res.status === 404) throw new RepoNotFoundError(repoId);
  if (res.status === 401 || res.status === 403) throw new GatedRepoError(repoId);
  if (res.status === 429) throw new RateLimitedError();
  if (!res.ok) throw new HfNetworkError(`Hub returned HTTP ${res.status} for ${repoId}`);
  return (await res.json()) as Record<string, unknown>;
}

/** Fetch an optional JSON document; returns undefined on any non-200. */
async function fetchOptionalJson(
  url: string,
  opts: FetchOptions,
): Promise<Record<string, unknown> | undefined> {
  const res = await request(url, opts);
  if (!res.ok) return undefined;
  try {
    return (await res.json()) as Record<string, unknown>;
  } catch {
    return undefined;
  }
}

/**
 * Fetch a model from the Hugging Face Hub and derive a {@link ModelSpec}.
 * Throws a typed {@link HfError} on failure so callers can fall back to manual
 * entry or prompt for a token.
 */
export async function fetchModelSpec(repoId: string, opts: FetchOptions = {}): Promise<ModelSpec> {
  const base = opts.baseUrl ?? HF_BASE_URL;
  const rev = opts.revision ?? "main";

  const modelInfo = await fetchModelInfo(repoId, opts);
  const config = await fetchOptionalJson(`${base}/${repoId}/resolve/${rev}/config.json`, opts);
  const safetensorsIndex = await fetchOptionalJson(
    `${base}/${repoId}/resolve/${rev}/model.safetensors.index.json`,
    opts,
  );

  const raw: RawModelData = {
    repoId,
    revision: rev,
    config,
    modelInfo: modelInfo as RawModelData["modelInfo"],
    safetensorsIndex: safetensorsIndex as RawModelData["safetensorsIndex"],
  };
  return deriveModelSpec(raw);
}
