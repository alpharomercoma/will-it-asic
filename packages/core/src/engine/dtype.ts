/** Bytes in one binary gibibyte. */
export const GIB = 1024 * 1024 * 1024;

/** Bytes in one decimal gigabyte (how vendors usually quote throughput-adjacent figures). */
export const GB = 1_000_000_000;

/**
 * Any numeric format a model's weights or KV cache might be stored in. Covers
 * both accelerator precisions and quantized weight dtypes.
 */
export type ByteDType =
  | "fp64"
  | "fp32"
  | "tf32"
  | "bf16"
  | "fp16"
  | "fp8"
  | "int8"
  | "int4"
  | "fp4";

const BYTES: Record<ByteDType, number> = {
  fp64: 8,
  fp32: 4,
  tf32: 4,
  bf16: 2,
  fp16: 2,
  fp8: 1,
  int8: 1,
  int4: 0.5,
  fp4: 0.5,
};

/** Bytes per element for a given dtype. */
export function bytesPerElement(dtype: ByteDType): number {
  return BYTES[dtype];
}

/** Convert a byte count to binary gibibytes. */
export function bytesToGiB(bytes: number): number {
  return bytes / GIB;
}

/** Convert binary gibibytes to a byte count. */
export function giBToBytes(giB: number): number {
  return giB * GIB;
}
