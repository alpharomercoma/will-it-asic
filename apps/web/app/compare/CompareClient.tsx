"use client";

import {
  type SortingState,
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  useReactTable,
} from "@tanstack/react-table";
import type { Accelerator, Cited, HostMachine } from "@will-it-asic/core";
import { baseConfiguration, cheapestCost } from "@will-it-asic/core";
import { useMemo, useState } from "react";

const VENDOR_ACCENT: Record<string, string> = {
  google: "bg-[#4285f4]",
  aws: "bg-[#ff9900]",
  intel: "bg-[#0071c5]",
  nvidia: "bg-[#76b900]",
};

/** Cheapest published per-hour rental across an accelerator's configurations. */
function minHourly(a: Accelerator): number | undefined {
  const costs = (a.configurations ?? [])
    .map((c) => cheapestCost(c.pricing)?.amountUSD)
    .filter((x): x is number => typeof x === "number");
  return costs.length ? Math.min(...costs) : undefined;
}

/** Host machine of the accelerator's base/default configuration. */
function hostOf(a: Accelerator): HostMachine | undefined {
  return baseConfiguration(a)?.host;
}

function Sourced({
  cited,
  suffix,
  display,
}: {
  cited?: Cited<number> | undefined;
  suffix?: string;
  /** Override the rendered text (e.g. a formatted memory size). */
  display?: string;
}) {
  if (!cited) return <span className="text-muted">n/a</span>;
  return (
    <a
      href={cited.source.url}
      target="_blank"
      rel="noreferrer"
      title={`${cited.source.title} · ${cited.source.publisher}`}
      className="text-ink underline decoration-line decoration-dotted underline-offset-2 hover:decoration-accent"
    >
      {display ?? `${cited.value}${suffix ?? ""}`}
    </a>
  );
}

/** Human-readable HBM size: sub-1 GiB chips (early TPUs) read better in MiB. */
function formatMem(giB: number): string {
  if (giB < 1) {
    const miB = giB * 1024;
    return `${miB < 10 ? Math.round(miB * 10) / 10 : Math.round(miB)} MiB`;
  }
  return `${giB} GiB`;
}

/** One tightly-coupled scale unit, named (a GPU node, a TPU pod, a single card). */
function shortUnit(name: string): string {
  const n = name.toLowerCase();
  if (n.includes("card")) return "card";
  if (n.includes("server")) return "server";
  if (n.includes("pod")) return "pod";
  if (n.includes("node")) return "node";
  if (n.includes("host")) return "host";
  return name;
}

const col = createColumnHelper<Accelerator>();

export function CompareClient({ data }: { data: Accelerator[] }) {
  const [sorting, setSorting] = useState<SortingState>([{ id: "memory", desc: true }]);
  const [kind, setKind] = useState<"all" | "asic" | "gpu">("all");

  const rows = useMemo(
    () => (kind === "all" ? data : data.filter((a) => a.kind === kind)),
    [data, kind],
  );

  const columns = useMemo(
    () => [
      col.accessor((a) => a.chipName.value, {
        id: "chip",
        header: "Accelerator",
        cell: (c) => (
          <div className="flex items-center gap-2 whitespace-nowrap">
            <span
              aria-hidden
              className={`h-2.5 w-2.5 shrink-0 rounded-full ${VENDOR_ACCENT[c.row.original.vendor] ?? "bg-line"}`}
            />
            <span>
              <span className="font-600">{c.getValue()}</span>
              <span className="eyebrow ml-0 block">{c.row.original.vendor}</span>
            </span>
          </div>
        ),
      }),
      col.accessor((a) => a.releaseYear.value, { id: "year", header: "Year" }),
      col.accessor((a) => a.memory.capacityGiB.value, {
        id: "memory",
        header: "Memory",
        cell: (c) => (
          <Sourced
            cited={c.row.original.memory.capacityGiB}
            display={formatMem(c.row.original.memory.capacityGiB.value)}
          />
        ),
      }),
      col.accessor((a) => a.memory.bandwidthGBs?.value ?? 0, {
        id: "bw",
        header: "BW (GB/s)",
        cell: (c) => <Sourced cited={c.row.original.memory.bandwidthGBs} />,
      }),
      col.accessor((a) => a.compute.bf16?.dense ?? 0, {
        id: "bf16",
        header: "BF16 dense",
        cell: (c) => {
          const t = c.row.original.compute.bf16;
          return t ? (
            <a
              href={t.source.url}
              target="_blank"
              rel="noreferrer"
              className="text-ink underline decoration-line decoration-dotted underline-offset-2 hover:decoration-accent"
            >
              {t.dense} {t.unit ?? "TFLOPS"}
            </a>
          ) : (
            <span className="text-muted">n/a</span>
          );
        },
      }),
      col.accessor((a) => a.compute.fp8?.dense ?? 0, {
        id: "fp8",
        header: "FP8 dense",
        cell: (c) => {
          const t = c.row.original.compute.fp8;
          return t ? (
            <a
              href={t.source.url}
              target="_blank"
              rel="noreferrer"
              className="text-ink underline decoration-line decoration-dotted underline-offset-2 hover:decoration-accent"
            >
              {t.dense}
            </a>
          ) : (
            <span className="text-muted">n/a</span>
          );
        },
      }),
      col.accessor((a) => a.tdpWatts?.value ?? 0, {
        id: "tdp",
        header: "TDP (W)",
        cell: (c) => <Sourced cited={c.row.original.tdpWatts} />,
      }),
      col.accessor((a) => a.scale.chipsPerScaleUnit.value, {
        id: "scale",
        header: "Scale unit",
        cell: (c) => {
          const s = c.row.original.scale;
          return (
            <span className="whitespace-nowrap">
              <span className="text-ink">{s.chipsPerScaleUnit.value}</span>{" "}
              <span className="text-muted">{shortUnit(s.scaleUnitName)}</span>
            </span>
          );
        },
      }),
      col.accessor((a) => hostOf(a)?.vcpus?.value ?? 0, {
        id: "hostcpu",
        header: "Host vCPU",
        cell: (c) => {
          const h = hostOf(c.row.original);
          return h?.vcpus ? <Sourced cited={h.vcpus} /> : <span className="text-muted">n/a</span>;
        },
      }),
      col.accessor((a) => hostOf(a)?.ramGiB?.value ?? 0, {
        id: "hostram",
        header: "Host RAM (GB)",
        cell: (c) => {
          const h = hostOf(c.row.original);
          return h?.ramGiB ? <Sourced cited={h.ramGiB} /> : <span className="text-muted">n/a</span>;
        },
      }),
      col.accessor((a) => hostOf(a)?.processor ?? "", {
        id: "cpu",
        header: "Host processor",
        cell: (c) => {
          const h = hostOf(c.row.original);
          return h?.processor ? (
            <span className="text-ink">{h.processor}</span>
          ) : (
            <span className="text-muted">n/a</span>
          );
        },
      }),
      col.accessor((a) => minHourly(a) ?? Number.POSITIVE_INFINITY, {
        id: "price",
        header: "$/hr (from)",
        cell: (c) => {
          const v = minHourly(c.row.original);
          return v != null ? `$${v}` : <span className="text-muted">n/a</span>;
        },
      }),
      col.accessor((a) => a.availability.value, { id: "avail", header: "Availability" }),
    ],
    [],
  );

  const table = useReactTable({
    data: rows,
    columns,
    state: { sorting },
    onSortingChange: setSorting,
    getCoreRowModel: getCoreRowModel(),
    getSortedRowModel: getSortedRowModel(),
  });

  return (
    <div>
      <div className="mb-4 flex gap-1 text-sm">
        {(["all", "asic", "gpu"] as const).map((k) => (
          <button
            key={k}
            type="button"
            onClick={() => setKind(k)}
            className={`rounded-md px-3 py-1.5 font-mono text-xs uppercase tracking-wide ${
              kind === k ? "bg-accent text-white" : "border border-line text-muted"
            }`}
          >
            {k}
          </button>
        ))}
      </div>

      <div className="card overflow-x-auto">
        <table className="w-full border-collapse text-sm">
          <thead>
            {table.getHeaderGroups().map((hg) => (
              <tr key={hg.id} className="border-b border-line">
                {hg.headers.map((h) => (
                  <th
                    key={h.id}
                    className="whitespace-nowrap px-3 py-2.5 text-left font-mono text-xs font-600 text-muted"
                  >
                    <button
                      type="button"
                      onClick={h.column.getToggleSortingHandler()}
                      className="select-none hover:text-ink"
                    >
                      {flexRender(h.column.columnDef.header, h.getContext())}
                      {{ asc: " ▲", desc: " ▼" }[h.column.getIsSorted() as string] ?? ""}
                    </button>
                  </th>
                ))}
              </tr>
            ))}
          </thead>
          <tbody>
            {table.getRowModel().rows.map((r) => (
              <tr key={r.id} className="border-b border-line last:border-0 hover:bg-paper">
                {r.getVisibleCells().map((cell) => (
                  <td key={cell.id} className="whitespace-nowrap px-3 py-2.5 font-mono text-sm">
                    {flexRender(cell.column.columnDef.cell, cell.getContext())}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-3 max-w-3xl font-mono text-xs leading-relaxed text-muted">
        Underlined values link to their primary source. Scale unit is the largest tightly-coupled
        group of chips, a single card, a GPU node, or a full TPU pod. Compute is stored dense:
        NVIDIA headline tensor numbers include 2:4 sparsity, so we halve them to the dense value for
        a fair comparison.
      </p>
    </div>
  );
}
