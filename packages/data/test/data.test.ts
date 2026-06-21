import { Accelerator, SupportNote } from "@will-it-asic/core";
import { describe, expect, test } from "vitest";
import { accelerators, acceleratorsById, supportNotes } from "../src/registry";

const URL_RE = /^https?:\/\/.+/;

function isCitation(v: unknown): v is { url: string; title: string; publisher: string } {
  return (
    typeof v === "object" &&
    v !== null &&
    "url" in v &&
    typeof (v as { url: unknown }).url === "string"
  );
}

/** Recursively collect every Citation-like object in a value. */
function collectCitations(
  value: unknown,
  out: { url: string; title: string; publisher: string }[] = [],
) {
  if (Array.isArray(value)) {
    for (const item of value) collectCitations(item, out);
  } else if (typeof value === "object" && value !== null) {
    if (isCitation(value)) out.push(value);
    for (const v of Object.values(value)) collectCitations(v, out);
  }
  return out;
}

/** Recursively find every cited spec wrapper ({ value, source }). */
function collectCitedWrappers(value: unknown, out: { value: unknown; source?: unknown }[] = []) {
  if (Array.isArray(value)) {
    for (const item of value) collectCitedWrappers(item, out);
  } else if (typeof value === "object" && value !== null) {
    if ("value" in value && "source" in value)
      out.push(value as { value: unknown; source?: unknown });
    for (const v of Object.values(value)) collectCitedWrappers(v, out);
  }
  return out;
}

describe("dataset integrity", () => {
  test("ships a meaningful number of accelerators", () => {
    expect(accelerators.length).toBeGreaterThanOrEqual(20);
  });

  test("every accelerator validates against the schema", () => {
    for (const a of accelerators) {
      expect(() => Accelerator.parse(a)).not.toThrow();
    }
  });

  test("every support note validates against the schema", () => {
    for (const n of supportNotes) {
      expect(() => SupportNote.parse(n)).not.toThrow();
    }
  });

  test("accelerator ids are unique and indexed", () => {
    const ids = accelerators.map((a) => a.id);
    expect(new Set(ids).size).toBe(ids.length);
    for (const id of ids) {
      expect(acceleratorsById.get(id)?.id).toBe(id);
    }
  });
});

describe("every spec is cited", () => {
  test.each(accelerators.map((a) => [a.id, a] as const))(
    "%s — citations are valid URLs",
    (_id, a) => {
      const citations = collectCitations(a);
      expect(citations.length).toBeGreaterThan(0);
      for (const c of citations) {
        expect(c.url).toMatch(URL_RE);
        expect(c.title.length).toBeGreaterThan(0);
        expect(c.publisher.length).toBeGreaterThan(0);
      }
    },
  );

  test.each(accelerators.map((a) => [a.id, a] as const))(
    "%s — every cited value has a source URL",
    (_id, a) => {
      const wrappers = collectCitedWrappers(a);
      expect(wrappers.length).toBeGreaterThan(0);
      for (const w of wrappers) {
        expect(isCitation(w.source)).toBe(true);
      }
    },
  );

  test.each(accelerators.map((a) => [a.id, a] as const))(
    "%s — has at least one top-level source",
    (_id, a) => {
      expect(a.sources.length).toBeGreaterThanOrEqual(1);
    },
  );

  test("priced entries with an amount carry an as-of date", () => {
    for (const a of accelerators) {
      for (const p of a.pricing ?? []) {
        if (p.amountUSD !== undefined) {
          expect(p.asOf, `${a.id} pricing missing asOf`).toBeDefined();
        }
      }
    }
  });
});

describe("coverage", () => {
  test("includes all four vendor families", () => {
    const vendors = new Set(accelerators.map((a) => a.vendor));
    expect(vendors).toContain("google");
    expect(vendors).toContain("aws");
    expect(vendors).toContain("intel");
    expect(vendors).toContain("nvidia");
  });

  test("has both ASICs and GPUs for apples-to-apples comparison", () => {
    expect(accelerators.some((a) => a.kind === "asic")).toBe(true);
    expect(accelerators.some((a) => a.kind === "gpu")).toBe(true);
  });
});
