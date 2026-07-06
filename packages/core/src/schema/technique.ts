import { z } from "zod";
import { Citation } from "./citation";
import { isoDate } from "./citation";
import { SupportMode, SupportStatus } from "./support-note";

/**
 * How a model is trained. Each method has a very different memory footprint:
 *  - pretrain / full-finetune: full model states (weights + grads + optimizer)
 *  - lora: base weights frozen; only low-rank adapters carry grads + optimizer
 *  - qlora: base weights quantized to 4-bit (NF4) + bf16 adapters
 */
export const TrainingMethod = z.enum(["pretrain", "full-finetune", "lora", "qlora"]);
export type TrainingMethod = z.infer<typeof TrainingMethod>;

/** Sharding strategy for training (how model states divide across chips). */
export const ShardingStrategy = z.enum(["none", "zero3", "fsdp"]);
export type ShardingStrategy = z.infer<typeof ShardingStrategy>;

/** Precision the KV cache is stored at during inference. */
export const KvCacheDtype = z.enum(["bf16", "fp16", "fp8", "int8"]);
export type KvCacheDtype = z.infer<typeof KvCacheDtype>;

/**
 * A curated, cited statement about whether a technique works on an accelerator.
 * `target` matches an accelerator id OR a family substring (lowercased), e.g.
 * "tpu", "trainium", "gaudi", "nvidia". This is what powers the UNSUPPORTED
 * verdict for combos like bitsandbytes QLoRA on TPU or GPTQ on Gaudi.
 */
export const TechniqueSupportNote = z.object({
  /** Technique slug, e.g. "qlora", "lora", "gptq", "awq", "gguf", "int4", "fp8". */
  technique: z.string().min(1),
  /** Accelerator id or family substring this note applies to. */
  target: z.string().min(1),
  mode: SupportMode,
  status: SupportStatus,
  summary: z.string().min(1),
  /** The chip's native path to suggest when the technique is unsupported. */
  nativeAlternative: z.string().optional(),
  source: Citation,
  asOf: isoDate,
});
export type TechniqueSupportNote = z.infer<typeof TechniqueSupportNote>;

/** A single suggested hyperparameter for a training method (cited guidance). */
export const Hyperparameter = z.object({
  name: z.string().min(1),
  value: z.string().min(1),
  note: z.string().optional(),
});
export type Hyperparameter = z.infer<typeof Hyperparameter>;

/** Display + citation info for a training method (memory model, defaults). */
export const TrainingMethodInfo = z.object({
  method: TrainingMethod,
  label: z.string().min(1),
  /** One-line description, including the memory implication. */
  summary: z.string().min(1),
  /** What is trainable vs frozen. */
  trainableNote: z.string().min(1),
  /** Suggested default hyperparameters, each cited via `sources`. */
  hyperparameters: z.array(Hyperparameter),
  sources: z.array(Citation).min(1),
});
export type TrainingMethodInfo = z.infer<typeof TrainingMethodInfo>;

/** Display + citation info for an inference technique. */
export const InferenceTechniqueInfo = z.object({
  /** Slug, e.g. "fp8", "int8", "int4", "kv-fp8", "tensor-parallel". */
  id: z.string().min(1),
  label: z.string().min(1),
  summary: z.string().min(1),
  sources: z.array(Citation).min(1),
});
export type InferenceTechniqueInfo = z.infer<typeof InferenceTechniqueInfo>;
