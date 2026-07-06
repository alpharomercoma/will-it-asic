import type {
  Accelerator,
  ConfigCost,
  ConfigurationOutcome,
  ModelSpec,
  VerdictResult,
} from "@will-it-asic/core";
import { formatBytes } from "@will-it-asic/core";
import Table from "cli-table3";
import pc from "picocolors";

const VENDOR_ORDER: Record<string, number> = {
  google: 0,
  aws: 1,
  intel: 2,
  nvidia: 3,
  amd: 4,
  other: 5,
};

/** Logical ordering for lists/selectors: by vendor, then generation (oldest to newest). */
export function sortAccelerators(list: Accelerator[]): Accelerator[] {
  return [...list].sort(
    (a, b) =>
      (VENDOR_ORDER[a.vendor] ?? 9) - (VENDOR_ORDER[b.vendor] ?? 9) ||
      a.releaseYear.value - b.releaseYear.value ||
      a.id.localeCompare(b.id),
  );
}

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
    const rows: [string, number][] = [];
    if (breakdown.frozenWeights > 0) {
      rows.push(["Frozen base", breakdown.frozenWeights]);
      rows.push(["Adapter weights", breakdown.weights]);
      rows.push(["Adapter gradients", breakdown.gradients]);
      rows.push(["Adapter optimizer", breakdown.optimizerStates]);
    } else {
      rows.push(["Weights", breakdown.weights]);
      rows.push(["Gradients", breakdown.gradients]);
      rows.push(["Optimizer states", breakdown.optimizerStates]);
    }
    rows.push(["Activations", breakdown.activations]);
    rows.push(["Overhead", breakdown.overhead]);
    rows.push(["Total", breakdown.total]);
    return rows;
  }
  return [
    ["Weights", breakdown.weights],
    ["KV cache", breakdown.kvCache],
    ["Overhead", breakdown.overhead],
    ["Total", breakdown.total],
  ];
}

function formatCost(cost?: ConfigCost): string {
  if (!cost) return pc.dim("price not listed");
  if (cost.amountUSD == null) return pc.dim(cost.note ?? "price not listed");
  const flags = [cost.provider, cost.isMarketEstimate ? "est." : undefined]
    .filter(Boolean)
    .join(", ");
  return `from $${cost.amountUSD}/${cost.per ?? "hr"}${flags ? pc.dim(` (${flags})`) : ""}`;
}

function pct(frac: number): string {
  return Number.isFinite(frac) ? `${Math.round(frac * 100)}%` : "overflow";
}

/** One-line host machine summary for a configuration, or undefined if unknown. */
function hostSummary(a: Accelerator, configId?: string): string | undefined {
  const h = a.configurations?.find((c) => c.id === configId)?.host;
  if (!h) return undefined;
  const parts = [
    h.machineType,
    h.processor,
    h.vcpus ? `${h.vcpus.value} vCPU` : undefined,
    h.ramGiB ? `${h.ramGiB.value} GB` : undefined,
    h.nicGbps ? `${h.nicGbps.value} Gbps` : undefined,
  ].filter(Boolean);
  return parts.length ? parts.join(" · ") : undefined;
}

function configLine(label: string, c: ConfigurationOutcome): string {
  const fit = c.fits ? pc.green("fits") : pc.red("too small");
  const detail = `${c.chips} chips · ${fit} · ${pct(c.occupancyFraction)} full`;
  return `${pc.bold(label)} ${c.name} ${pc.dim("(")}${detail}${pc.dim(")")} · ${formatCost(c.cost)}`;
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
    lines.push(`${pc.bold("Min chips to fit:")} ${result.chipsNeeded} ${detail}`);
  } else {
    lines.push(`${pc.bold("Min chips to fit:")} ${pc.red("more than the system supports")}`);
  }

  const occAt =
    result.effectiveChips !== result.chipsNeeded
      ? pc.dim(` (at ${result.effectiveChips} chips)`)
      : "";
  lines.push(`${pc.bold("Occupancy:")} ${pct(result.occupancyFraction)} per chip${occAt}`);

  // Selected size (if pinned) drives the verdict above; always show the smallest that fits.
  if (result.selectedConfiguration) {
    lines.push(configLine("Selected size:", result.selectedConfiguration));
    const host = hostSummary(accelerator, result.selectedConfiguration.id);
    if (host) lines.push(`  ${pc.dim(`host: ${host}`)}`);
  }
  if (
    result.recommendedConfiguration &&
    result.recommendedConfiguration.id !== result.selectedConfiguration?.id
  ) {
    lines.push(configLine("Smallest fit:", result.recommendedConfiguration));
    const host = hostSummary(accelerator, result.recommendedConfiguration.id);
    if (host) lines.push(`  ${pc.dim(`host: ${host}`)}`);
  }
  if (result.safeContext != null) {
    lines.push(`${pc.bold("Safe context:")} ~${result.safeContext.toLocaleString()} tokens`);
  }
  if (result.verdict === "UNSUPPORTED" && result.nativeAlternative) {
    lines.push(`${pc.bold("Native path:")} ${pc.cyan(result.nativeAlternative)}`);
  }

  if (result.reasons.length) {
    lines.push("");
    for (const reason of result.reasons) lines.push(`  ${pc.dim("•")} ${reason}`);
  }

  const a = result.assumptions;
  const bits = [
    a.method ? `method ${a.method}` : undefined,
    `batch ${a.batchSize}`,
    `ctx ${a.seqLen}`,
    a.kvDtype ? `kv ${a.kvDtype}` : undefined,
    a.tensorParallel ? `tp ${a.tensorParallel}` : undefined,
    `usable ${Math.round(a.usableFraction * 100)}%`,
    a.optimizer,
    a.loraRank ? `r=${a.loraRank}` : undefined,
    a.shardingStrategy,
  ].filter(Boolean);
  lines.push("");
  lines.push(pc.dim(`Assumptions: ${bits.join(" · ")}`));

  if (result.citations.length) {
    lines.push("");
    lines.push(pc.dim("Sources:"));
    for (const c of result.citations) lines.push(pc.dim(`  - ${c.title} · ${c.url}`));
  }
  lines.push("");
  lines.push(pc.dim("Estimates from published specs; validate against a real run."));
  return lines.join("\n");
}

export function renderAcceleratorList(accelerators: Accelerator[]): string {
  const table = new Table({
    head: ["id", "vendor", "family", "mem (GiB)", "bf16", "avail"].map((h) => pc.dim(h)),
    style: { head: [] },
  });
  for (const a of sortAccelerators(accelerators)) {
    table.push([
      a.id,
      a.vendor,
      `${a.family} ${a.generation}`,
      String(a.memory.capacityGiB.value),
      a.compute.bf16 ? `${a.compute.bf16.dense}` : pc.dim("n/a"),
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
    ["Bandwidth", a.memory.bandwidthGBs ? `${a.memory.bandwidthGBs.value} GB/s` : "n/a"],
    ["Scale unit", `${a.scale.chipsPerScaleUnit.value}× (${a.scale.scaleUnitName})`],
    ["Compiler", a.software.compiler],
    ["Frameworks", a.software.frameworks.join(", ")],
    ["Availability", a.availability.value],
    ["Workloads", a.workloads.join(", ")],
  ];
  if (a.tdpWatts) rows.push(["TDP", `${a.tdpWatts.value} W`]);
  for (const [k, v] of rows) lines.push(`  ${pc.bold(k.padEnd(13))} ${v}`);

  if (a.configurations?.length) {
    lines.push("");
    lines.push(pc.dim("Configurations (size · host · price):"));
    for (const c of a.configurations) {
      const hostParts = [
        c.host?.processor,
        c.host?.vcpus ? `${c.host.vcpus.value} vCPU/${c.host.ramGiB?.value ?? "?"} GB` : undefined,
      ].filter(Boolean);
      const host = hostParts.length ? ` · ${hostParts.join(", ")}` : "";
      const price = c.pricing?.find((p) => p.amountUSD != null);
      const cost = price ? ` · $${price.amountUSD}/${price.per ?? "hr"}` : "";
      lines.push(pc.dim(`  ${c.name} (${c.chips.value} chips)${host}${cost}`));
    }
  }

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
  for (const c of a.sources) lines.push(pc.dim(`  - ${c.title} · ${c.url}`));
  return lines.join("\n");
}
