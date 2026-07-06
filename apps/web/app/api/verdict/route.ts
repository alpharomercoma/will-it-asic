import {
  type KvCacheDtype,
  type Mode,
  type ModelDType,
  type ModelSpec,
  type Optimizer,
  type TrainingMethod,
  evaluate,
} from "@will-it-asic/core";
import { getAcceleratorById, supportNotes, techniqueSupportNotes } from "@will-it-asic/data";
import { HfError, fetchModelSpec } from "@will-it-asic/hf";

export const revalidate = 86400;

/**
 * Public verdict API.
 *   GET /api/verdict?model=<hf-id>&chip=<id>&mode=inference[&ctx=&batch=&dtype=&optimizer=&ck=1]
 *   GET /api/verdict?params=70&chip=h100-sxm   (manual, no Hugging Face)
 */
export async function GET(request: Request): Promise<Response> {
  const q = new URL(request.url).searchParams;
  const chipId = q.get("chip")?.trim();
  const modelId = q.get("model")?.trim();
  const params = q.get("params");

  if (!chipId) return Response.json({ error: "Missing ?chip=" }, { status: 400 });
  const accelerator = getAcceleratorById(chipId);
  if (!accelerator) return Response.json({ error: `Unknown chip '${chipId}'.` }, { status: 404 });
  if (!modelId && !params) {
    return Response.json(
      { error: "Provide ?model=<hf-id> or ?params=<billions>." },
      { status: 400 },
    );
  }

  let model: ModelSpec;
  try {
    model = modelId
      ? await fetchModelSpec(modelId, { token: process.env.HF_TOKEN })
      : {
          id: "custom",
          paramsB: Number(params),
          dtype: (q.get("dtype") as ModelDType) ?? "bf16",
          numLayers: q.get("layers") ? Number(q.get("layers")) : undefined,
          hiddenSize: q.get("hidden") ? Number(q.get("hidden")) : undefined,
          source: "manual",
        };
  } catch (err) {
    if (err instanceof HfError)
      return Response.json({ error: err.message, code: err.code }, { status: 422 });
    return Response.json({ error: "Failed to resolve model." }, { status: 500 });
  }

  const dtype = q.get("dtype") as ModelDType | null;
  const result = evaluate({
    model: dtype ? { ...model, dtype } : model,
    accelerator,
    mode: (q.get("mode") as Mode) === "training" ? "training" : "inference",
    seqLen: q.get("ctx") ? Number(q.get("ctx")) : undefined,
    batchSize: q.get("batch") ? Number(q.get("batch")) : undefined,
    method: (q.get("method") as TrainingMethod) ?? undefined,
    loraRank: q.get("r") ? Number(q.get("r")) : undefined,
    optimizer: (q.get("optimizer") as Optimizer) ?? undefined,
    activationCheckpointing: q.get("ck") === "1",
    kvDtype: (q.get("kv") as KvCacheDtype) ?? undefined,
    tensorParallel: q.get("tp") ? Number(q.get("tp")) : undefined,
    configurationId: q.get("cfg") ?? undefined,
    supportNotes,
    techniqueSupportNotes,
  });

  return Response.json(
    { model, verdict: result },
    { headers: { "Cache-Control": "s-maxage=86400, stale-while-revalidate=604800" } },
  );
}
