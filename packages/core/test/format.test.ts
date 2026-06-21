import { describe, expect, test } from "vitest";
import { formatBytes } from "../src/engine/format";

describe("formatBytes", () => {
  test("formats gibibytes", () => {
    expect(formatBytes(140_000_000_000)).toBe("130 GiB"); // 130.4 -> 0 dp when >= 100
  });
  test("formats tebibytes", () => {
    expect(formatBytes(1.26e12)).toBe("1.1 TiB");
  });
  test("formats small values with one decimal", () => {
    expect(formatBytes(2_684_354_560)).toBe("2.5 GiB");
  });
  test("handles zero", () => {
    expect(formatBytes(0)).toBe("0 B");
  });
});
