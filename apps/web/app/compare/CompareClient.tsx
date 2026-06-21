"use client";

import {
  type SortingState,
  createColumnHelper,
  flexRender,
  getCoreRowModel,
  getSortedRowModel,
  useReactTable,
} from "@tanstack/react-table";
import type { Accelerator, Cited } from "@will-it-asic/core";
import { useMemo, useState } from "react";

function Sourced({ cited, suffix }: { cited?: Cited<number> | undefined; suffix?: string }) {
  if (!cited) return <span className="text-faint">—</span>;
  return (
    <a
      href={cited.source.url}
      target="_blank"
      rel="noreferrer"
      title={`${cited.source.title} — ${cited.source.publisher}`}
      className="text-ink underline decoration-line decoration-dotted underline-offset-2 hover:decoration-accent"
    >
      {cited.value}
      {suffix}
    </a>
  );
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
          <div className="whitespace-nowrap">
            <span className="font-600">{c.getValue()}</span>
            <span className="eyebrow ml-0 block">{c.row.original.vendor}</span>
          </div>
        ),
      }),
      col.accessor((a) => a.releaseYear.value, { id: "year", header: "Year" }),
      col.accessor((a) => a.memory.capacityGiB.value, {
        id: "memory",
        header: "Memory (GiB)",
        cell: (c) => <Sourced cited={c.row.original.memory.capacityGiB} />,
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
            <span className="text-faint">—</span>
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
            <span className="text-faint">—</span>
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
        header: "Chips/unit",
        cell: (c) => c.row.original.scale.chipsPerScaleUnit.value,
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
      <p className="mt-3 font-mono text-xs text-faint">
        Underlined values link to their primary source. Compute figures are dense (NVIDIA headline
        numbers include sparsity; we store the dense value).
      </p>
    </div>
  );
}
