import process from "node:process";
import {
  type KvCacheDtype,
  type Mode,
  type ModelDType,
  type ModelSpec,
  type Optimizer,
  type TrainingMethod,
  evaluate,
} from "@will-it-asic/core";
import {
  accelerators,
  getAcceleratorById,
  supportNotes,
  techniqueSupportNotes,
} from "@will-it-asic/data";
import { HfError, fetchModelSpec } from "@will-it-asic/hf";
import { Command } from "commander";
import pc from "picocolors";
import { renderAcceleratorList, renderSpecSheet, renderVerdict } from "./render";

interface ModelOpts {
  params?: string;
  dtype?: string;
  layers?: string;
  hidden?: string;
  heads?: string;
  kvHeads?: string;
  headDim?: string;
  context?: string;
  hfToken?: string;
}

function n(v: string | undefined): number | undefined {
  if (v == null) return undefined;
  const num = Number(v);
  return Number.isFinite(num) ? num : undefined;
}

async function resolveModel(modelId: string, opts: ModelOpts): Promise<ModelSpec> {
  if (opts.params) {
    return {
      id: modelId,
      paramsB: Number(opts.params),
      dtype: (opts.dtype as ModelDType) ?? "bf16",
      hiddenSize: n(opts.hidden),
      numLayers: n(opts.layers),
      numAttentionHeads: n(opts.heads),
      numKeyValueHeads: n(opts.kvHeads),
      headDim: n(opts.headDim),
      maxContext: n(opts.context),
      source: "manual",
    };
  }
  return fetchModelSpec(modelId, { token: opts.hfToken ?? process.env.HF_TOKEN });
}

function exitForVerdict(verdict: string): number {
  if (verdict === "RUNS" || verdict === "TIGHT") return 0;
  if (verdict === "WONT_FIT" || verdict === "UNSUPPORTED") return 2;
  return 1; // UNKNOWN
}

function evalArgs(model: ModelSpec, acceleratorId: string, opts: CheckOpts) {
  const accelerator = getAcceleratorById(acceleratorId);
  if (!accelerator) {
    throw new Error(
      `Unknown accelerator '${acceleratorId}'. Run \`will-it-asic list\` to see options.`,
    );
  }
  const spec = opts.dtype ? { ...model, dtype: opts.dtype as ModelDType } : model;
  const result = evaluate({
    model: spec,
    accelerator,
    mode: (opts.mode as Mode) ?? "inference",
    batchSize: n(opts.batch),
    seqLen: n(opts.context),
    method: opts.method as TrainingMethod | undefined,
    optimizer: opts.optimizer as Optimizer | undefined,
    loraRank: n(opts.loraRank),
    activationCheckpointing: opts.checkpointing,
    kvDtype: opts.kvDtype as KvCacheDtype | undefined,
    tensorParallel: n(opts.tensorParallel),
    configurationId: opts.configuration,
    supportNotes,
    techniqueSupportNotes,
  });
  return { accelerator, result, spec };
}

interface CheckOpts extends ModelOpts {
  accelerator?: string;
  mode?: string;
  batch?: string;
  method?: string;
  optimizer?: string;
  loraRank?: string;
  checkpointing?: boolean;
  kvDtype?: string;
  tensorParallel?: string;
  configuration?: string;
  json?: boolean;
}

const program = new Command();

program
  .name("will-it-asic")
  .description(
    "Will it run on an ASIC? Memory + compiler-compatibility verdicts for AI accelerators.",
  )
  .version("0.1.0");

program
  .argument("[model]", "Hugging Face model id (e.g. meta-llama/Llama-3.1-70B)")
  .option("-a, --accelerator <id>", "accelerator id (see `will-it-asic list`)")
  .option("-m, --mode <mode>", "inference | training", "inference")
  .option("--context <n>", "context / sequence length")
  .option("--batch <n>", "batch size")
  .option("--dtype <dtype>", "weight dtype (bf16, fp16, fp8, int8, int4)")
  .option("--method <m>", "training method (pretrain, full-finetune, lora, qlora)")
  .option("--lora-rank <n>", "LoRA/QLoRA rank (default 16)")
  .option("--optimizer <name>", "training optimizer (adamw, adam8bit, sgd, adafactor)")
  .option("--checkpointing", "enable activation checkpointing (training)")
  .option("--kv-dtype <dtype>", "KV-cache dtype (bf16, fp16, fp8, int8), inference only")
  .option("--tensor-parallel <n>", "pinned tensor-parallel degree (inference)")
  .option("--configuration <id>", "configuration/size id (see `will-it-asic show <id>`)")
  .option("--params <B>", "params in billions (manual entry; skips Hugging Face)")
  .option("--layers <n>", "num layers (manual)")
  .option("--hidden <n>", "hidden size (manual)")
  .option("--heads <n>", "attention heads (manual)")
  .option("--kv-heads <n>", "key/value heads (manual, GQA)")
  .option("--head-dim <n>", "head dim (manual)")
  .option("--hf-token <token>", "Hugging Face token for gated models")
  .option("--json", "output JSON")
  .action(async (model: string | undefined, opts: CheckOpts) => {
    if (!model) {
      program.help();
      return;
    }
    if (!opts.accelerator) {
      console.error(pc.red("Missing --accelerator. Run `will-it-asic list` to see options."));
      process.exitCode = 1;
      return;
    }
    try {
      const spec = await resolveModel(model, opts);
      const { accelerator, result } = evalArgs(spec, opts.accelerator, opts);
      if (opts.json) {
        console.log(JSON.stringify(result, null, 2));
      } else {
        console.log(renderVerdict(result, accelerator, spec));
      }
      process.exitCode = exitForVerdict(result.verdict);
    } catch (err) {
      reportError(err);
      process.exitCode = 1;
    }
  });

program
  .command("list")
  .description("List all accelerators in the dataset")
  .action(() => {
    console.log(renderAcceleratorList(accelerators));
  });

program
  .command("show <acceleratorId>")
  .description("Show the cited spec sheet for one accelerator")
  .action((id: string) => {
    const a = getAcceleratorById(id);
    if (!a) {
      console.error(pc.red(`Unknown accelerator '${id}'.`));
      process.exitCode = 1;
      return;
    }
    console.log(renderSpecSheet(a));
  });

program
  .command("compare <model>")
  .description("Compare a model across several accelerators")
  .requiredOption("--accelerators <ids>", "comma-separated accelerator ids")
  .option("-m, --mode <mode>", "inference | training", "inference")
  .option("--context <n>", "context / sequence length")
  .option("--batch <n>", "batch size")
  .option("--dtype <dtype>", "weight dtype")
  .option("--method <m>", "training method (pretrain, full-finetune, lora, qlora)")
  .option("--lora-rank <n>", "LoRA/QLoRA rank")
  .option("--kv-dtype <dtype>", "KV-cache dtype (inference)")
  .option("--tensor-parallel <n>", "pinned tensor-parallel degree (inference)")
  .option("--params <B>", "params in billions (manual)")
  .option("--hf-token <token>", "Hugging Face token")
  .action(async (model: string, opts: CheckOpts & { accelerators: string }) => {
    try {
      const spec = await resolveModel(model, opts);
      const ids = opts.accelerators
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      for (const id of ids) {
        const a = getAcceleratorById(id);
        if (!a) {
          console.error(pc.red(`Unknown accelerator '${id}', skipping.`));
          continue;
        }
        const { accelerator, result } = evalArgs(spec, id, opts);
        console.log(renderVerdict(result, accelerator, spec));
      }
    } catch (err) {
      reportError(err);
      process.exitCode = 1;
    }
  });

function reportError(err: unknown): void {
  if (err instanceof HfError) {
    console.error(pc.red(`Hugging Face error (${err.code}): ${err.message}`));
  } else {
    console.error(pc.red((err as Error).message ?? String(err)));
  }
}

program.parseAsync(process.argv);
