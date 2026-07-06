import { HfError, searchModels } from "@will-it-asic/hf";

export const revalidate = 3600; // popular models shift slowly

export async function GET(request: Request): Promise<Response> {
  const url = new URL(request.url);
  const q = url.searchParams.get("q")?.trim();
  const limit = Number(url.searchParams.get("limit") ?? "8");

  if (!q) return Response.json([], { status: 200 });

  try {
    const results = await searchModels(q, {
      limit: Number.isFinite(limit) ? Math.min(Math.max(limit, 1), 20) : 8,
      pipelineTag: "text-generation",
      token: process.env.HF_TOKEN,
    });
    return Response.json(results, {
      headers: { "Cache-Control": "s-maxage=3600, stale-while-revalidate=86400" },
    });
  } catch (err) {
    if (err instanceof HfError) {
      return Response.json({ error: err.message, code: err.code }, { status: 502 });
    }
    return Response.json({ error: "Model search failed." }, { status: 500 });
  }
}
