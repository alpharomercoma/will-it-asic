import type { Accelerator, Citation, SupportNote, SupportStatus } from "../schema";
import type { ModelSpec } from "../schema/model-spec";

/** How confident we are the chip's compiler stack can run this model. */
export type CompilerSupport = "supported" | "likely" | "unknown" | "unsupported";

export type Mode = "inference" | "training";

/**
 * Architecture families with broad, documented support across the major ASIC
 * compiler stacks (XLA, Neuron, Gaudi). Matched as lowercase substrings against
 * the model's `architecture` string or repo id. Used only to raise confidence to
 * "likely" — never to "supported", which we reserve for GPUs/CUDA.
 */
const WELL_SUPPORTED_FAMILIES = [
  "llama",
  "mistral",
  "mixtral",
  "qwen",
  "gemma",
  "phi",
  "gpt2",
  "gptneox",
  "gptbigcode",
  "starcoder",
  "falcon",
  "mpt",
  "opt",
  "bloom",
  "stablelm",
  "bert",
  "roberta",
  "distilbert",
  "t5",
  "bart",
  "vit",
  "clip",
  "whisper",
  "resnet",
];

export interface CompatibilityInput {
  model: ModelSpec;
  accelerator: Accelerator;
  mode: Mode;
  supportNotes?: SupportNote[];
}

export interface CuratedMatch {
  status: SupportStatus;
  summary: string;
  source: Citation;
  asOf: string;
}

export interface CompatibilityResult {
  compilerSupport: CompilerSupport;
  curated?: CuratedMatch;
  citations: Citation[];
  reasons: string[];
}

function matchesFamily(model: ModelSpec): boolean {
  const haystack = `${model.architecture ?? ""} ${model.id}`.toLowerCase();
  return WELL_SUPPORTED_FAMILIES.some((fam) => haystack.includes(fam));
}

function compilerHeuristic(input: CompatibilityInput): CompilerSupport {
  const compiler = input.accelerator.software.compiler;
  // CUDA runs essentially the entire PyTorch/JAX ecosystem out of the box.
  if (compiler === "cuda") return "supported";
  // ASIC compilers: confident only for well-trodden architectures.
  if (compiler === "rocm" || compiler === "other") return "unknown";
  return matchesFamily(input.model) ? "likely" : "unknown";
}

function findCuratedNote(input: CompatibilityInput): CuratedMatch | undefined {
  const notes = input.supportNotes ?? [];
  const id = input.model.id.toLowerCase();
  const arch = (input.model.architecture ?? "").toLowerCase();
  for (const note of notes) {
    if (note.acceleratorId !== input.accelerator.id) continue;
    if (note.mode !== "both" && note.mode !== input.mode) continue;
    const pattern = note.modelPattern.toLowerCase();
    if (!id.includes(pattern) && !arch.includes(pattern)) continue;
    return { status: note.status, summary: note.summary, source: note.source, asOf: note.asOf };
  }
  return undefined;
}

/**
 * Resolve compiler/framework support for a model on an accelerator, combining a
 * conservative heuristic with any curated, cited support note.
 */
export function resolveCompatibility(input: CompatibilityInput): CompatibilityResult {
  const compilerSupport = compilerHeuristic(input);
  const curated = findCuratedNote(input);

  const citations: Citation[] = [input.accelerator.software.source];
  const reasons: string[] = [];

  const compiler = input.accelerator.software.compiler.toUpperCase();
  if (compilerSupport === "supported") {
    reasons.push(`${compiler} broadly supports PyTorch/JAX models.`);
  } else if (compilerSupport === "likely") {
    reasons.push(`Architecture is a well-supported family for ${compiler}.`);
  } else {
    reasons.push(`No confirmed ${compiler} support for this architecture.`);
  }

  if (curated) {
    citations.push(curated.source);
    reasons.push(curated.summary);
  }

  return { compilerSupport, curated, citations, reasons };
}
