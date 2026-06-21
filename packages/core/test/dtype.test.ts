import { describe, expect, test } from "vitest";
import { GIB, bytesPerElement } from "../src/engine/dtype";

describe("bytesPerElement", () => {
  test("fp32 and tf32 are 4 bytes", () => {
    expect(bytesPerElement("fp32")).toBe(4);
    expect(bytesPerElement("tf32")).toBe(4);
  });

  test("bf16 and fp16 are 2 bytes", () => {
    expect(bytesPerElement("bf16")).toBe(2);
    expect(bytesPerElement("fp16")).toBe(2);
  });

  test("fp8 and int8 are 1 byte", () => {
    expect(bytesPerElement("fp8")).toBe(1);
    expect(bytesPerElement("int8")).toBe(1);
  });

  test("int4 and fp4 are half a byte", () => {
    expect(bytesPerElement("int4")).toBe(0.5);
    expect(bytesPerElement("fp4")).toBe(0.5);
  });
});

describe("GIB", () => {
  test("is 1024^3 bytes", () => {
    expect(GIB).toBe(1024 * 1024 * 1024);
  });
});
