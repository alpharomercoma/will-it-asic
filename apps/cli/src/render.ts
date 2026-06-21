import type { Accelerator, ModelSpec, VerdictResult } from "@will-it-asic/core";
import { formatBytes } from "@will-it-asic/core";
import Table from "cli-table3";
import pc from "picocolors";

export function verdictBadge(verdict: VerdictResult["verdict"]): string {
  switch (verdict) {
    case "RUNS":
      return pc.bold(pc.green("✓ RUNS"));
    case "TIGHT":
      return pc.bold(pc.yellow("◐ TIGHT"));
    case "WONT_FIT":
      return pc.bold(pc.red("✗ WON'T FIT"));
    case "UNSUPPORTED":
      return pc.bold(pc.red("✗ UNSUPPORTED"));
    default:
      return pc.bold(pc.dim("? UNKNOWN"));
  }
}

function memoryRows(breakdown: VerdictResult["memory"]["breakdown"]): [string, number][] {
  if ("modelStates" in breakdown) {
    return [
      ["Weights", breakdown.weights],
      ["Gradients", breakdown.gradients],
      ["Optimizer states", breakdown.optimizerStates],
      ["Activations", breakdown.activations],
      ["Overhead", breakdown.overhead],
      ["Total", breakdown.total],
    ];
  }
  return [
    ["Weights", breakdown.weights],
    ["KV cache", breakdown.kvCache],
    ["Overhead", breakdown.overhead],
    ["Total", breakdown.total],
  ];
}

export function renderVerdict(
  result: VerdictResult,
  accelerator: Accelerator,
  model: ModelSpec,
): string {
  const lines: string[] = [];
  lines.push("");
  lines.push(
    `${verdictBadge(result.verdict)}  ${pc.bold(model.id)} ${pc.dim("on")} ${pc.bold(
      accelerator.chipName.value,
    )} ${pc.dim(`(${result.mode})`)}`,
  );
  lines.push("");

  const table = new Table({ head: [pc.dim("Memory"), pc.dim("Size")], style: { head: [] } });
  for (const [label, bytes] of memoryRows(result.memory.breakdown)) {
    const formatted = label === "Total" ? pc.bold(formatBytes(bytes)) : formatBytes(bytes);
    table.push([label === "Total" ? pc.bold(label) : label, formatted]);
  }
  lines.push(table.toString());

  const { sharding } = result;
  const usable = formatBytes(sharding.usableBytesPerChip);
  if (Number.isFinite(result.chipsNeeded)) {
    const detail = pc.dim(`(${formatBytes(sharding.perChipBytes)} per chip of ${usable} usable)`);
    lines.push(`${pc.bold("Chips needed:")} ${result.chipsNeeded} ${detail}`);
  } else {
    lines.push(`${pc.bold("Chips needed:")} ${pc.red("more than the system supports")}`);
  }

  if (result.reasons.length) {
    lines.push("");
    for (const reason of result.reasons) lines.push(`  ${pc.dim("•")} ${reason}`);
  }

  const a = result.assumptions;
  const bits = [
    `batch ${a.batchSize}`,
    `ctx ${a.seqLen}`,
    `usable ${Math.round(a.usableFraction * 100)}%`,
  ];
  if (a.optimizer) bits.push(a.optimizer);
  if (a.shardingStrategy) bits.push(a.shardingStrategy);
  lines.push("");
  lines.push(pc.dim(`Assumptions: ${bits.join(" · ")}`));

  if (result.citations.length) {
    lines.push("");
    lines.push(pc.dim("Sources:"));
    for (const c of result.citations) lines.push(pc.dim(`  - ${c.title} — ${c.url}`));
  }
  lines.push("");
  lines.push(pc.dim("Estimates from published specs — validate against a real run."));
  return lines.join("\n");
}

export function renderAcceleratorList(accelerators: Accelerator[]): string {
  const table = new Table({
    head: ["id", "vendor", "family", "mem (GiB)", "bf16", "avail"].map((h) => pc.dim(h)),
    style: { head: [] },
  });
  for (const a of accelerators) {
    table.push([
      a.id,
      a.vendor,
      `${a.family} ${a.generation}`,
      String(a.memory.capacityGiB.value),
      a.compute.bf16 ? `${a.compute.bf16.dense}` : pc.dim("—"),
      a.availability.value,
    ]);
  }
  return table.toString();
}

export function renderSpecSheet(a: Accelerator): string {
  const lines: string[] = [];
  lines.push("");
  lines.push(pc.bold(`${a.chipName.value} ${pc.dim(`(${a.id})`)}`));
  lines.push(pc.dim(`${a.vendor} · ${a.family} ${a.generation} · ${a.releaseYear.value}`));
  lines.push("");
  const rows: [string, string][] = [
    ["Memory", `${a.memory.capacityGiB.value} GiB ${a.memory.type.value}`],
    ["Bandwidth", a.memory.bandwidthGBs ? `${a.memory.bandwidthGBs.value} GB/s` : "—"],
    ["Scale unit", `${a.scale.chipsPerScaleUnit.value}× (${a.scale.scaleUnitName})`],
    ["Compiler", a.software.compiler],
    ["Frameworks", a.software.frameworks.join(", ")],
    ["Availability", a.availability.value],
    ["Workloads", a.workloads.join(", ")],
  ];
  if (a.tdpWatts) rows.push(["TDP", `${a.tdpWatts.value} W`]);
  for (const [k, v] of rows) lines.push(`  ${pc.bold(k.padEnd(13))} ${v}`);

  lines.push("");
  lines.push(pc.dim("Compute (peak, per chip):"));
  for (const [prec, t] of Object.entries(a.compute)) {
    if (!t) continue;
    lines.push(pc.dim(`  ${prec.padEnd(6)} ${t.dense} ${t.unit ?? "TFLOPS"}`));
  }
  if (a.notes?.length) {
    lines.push("");
    for (const n of a.notes) lines.push(pc.dim(`  ⚠ ${n}`));
  }
  lines.push("");
  lines.push(pc.dim("Sources:"));
  for (const c of a.sources) lines.push(pc.dim(`  - ${c.title} — ${c.url}`));
  return lines.join("\n");
}
