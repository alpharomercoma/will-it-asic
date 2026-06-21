import { z } from "zod";

/** Weight precision a model is run at (what the user wants to deploy/train in). */
export const ModelDType = z.enum(["fp32", "bf16", "fp16", "fp8", "int8", "int4"]);
export type ModelDType = z.infer<typeof ModelDType>;

/** Where each field of a {@link ModelSpec} came from. */
export const ModelSpecSource = z.enum(["hf-auto", "manual", "mixed"]);
export type ModelSpecSource = z.infer<typeof ModelSpecSource>;

/**
 * The normalized description of a model that the engine consumes. Produced by
 * the Hugging Face parser, the manual-entry form, or the CLI.
 */
export const ModelSpec = z.object({
  /** HF repo id or a user-supplied label, e.g. "meta-llama/Llama-3.1-70B". */
  id: z.string().min(1),
  displayName: z.string().optional(),
  /** Total parameters, in billions. */
  paramsB: z.number().positive(),
  /** Active parameters per token for MoE models, in billions. */
  activeParamsB: z.number().positive().optional(),
  isMoE: z.boolean().optional(),
  architecture: z.string().optional(),
  dtype: ModelDType,
  hiddenSize: z.number().int().positive().optional(),
  numLayers: z.number().int().positive().optional(),
  numAttentionHeads: z.number().int().positive().optional(),
  numKeyValueHeads: z.number().int().positive().optional(),
  headDim: z.number().int().positive().optional(),
  maxContext: z.number().int().positive().optional(),
  vocabSize: z.number().int().positive().optional(),
  /** True when paramsB was estimated from config dims rather than read exactly. */
  paramsEstimated: z.boolean().optional(),
  source: ModelSpecSource.optional(),
  /** Field name -> URL of the HF file the value was read from. */
  provenance: z.record(z.string(), z.string()).optional(),
});
export type ModelSpec = z.infer<typeof ModelSpec>;
