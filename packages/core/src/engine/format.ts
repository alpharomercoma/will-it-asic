import { GIB } from "./dtype";

const UNITS: [string, number][] = [
  ["TiB", GIB * 1024],
  ["GiB", GIB],
  ["MiB", 1024 * 1024],
  ["KiB", 1024],
];

/** Format a byte count as a human-readable binary size (e.g. "130 GiB"). */
export function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 B";
  for (const [name, size] of UNITS) {
    if (bytes >= size) {
      const v = bytes / size;
      return `${v >= 100 ? Math.round(v).toString() : v.toFixed(1)} ${name}`;
    }
  }
  return `${Math.round(bytes)} B`;
}
