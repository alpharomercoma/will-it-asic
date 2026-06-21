import { HfError, fetchModelSpec } from "@will-it-asic/hf";

export const revalidate = 86400; // model configs change rarely

function statusForCode(code: string): number {
  switch (code) {
    case "REPO_NOT_FOUND":
      return 404;
    case "GATED_REPO":
      return 403;
    case "RATE_LIMITED":
      return 429;
    case "INSUFFICIENT_DATA":
      return 422;
    default:
      return 502;
  }
}

export async function GET(request: Request): Promise<Response> {
  const url = new URL(request.url);
  const id = url.searchParams.get("id")?.trim();
  const revision = url.searchParams.get("rev")?.trim() || undefined;

  if (!id) {
    return Response.json({ error: "Missing ?id= (a Hugging Face model id)." }, { status: 400 });
  }

  try {
    const spec = await fetchModelSpec(id, { revision, token: process.env.HF_TOKEN });
    return Response.json(spec, {
      headers: { "Cache-Control": "s-maxage=86400, stale-while-revalidate=604800" },
    });
  } catch (err) {
    if (err instanceof HfError) {
      return Response.json(
        { error: err.message, code: err.code },
        { status: statusForCode(err.code) },
      );
    }
    return Response.json({ error: "Failed to fetch model from the Hub." }, { status: 500 });
  }
}
