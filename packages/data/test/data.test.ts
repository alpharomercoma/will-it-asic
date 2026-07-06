import {
  Accelerator,
  InferenceTechniqueInfo,
  SupportNote,
  TechniqueSupportNote,
  TrainingMethodInfo,
} from "@will-it-asic/core";
import { describe, expect, test } from "vitest";
import {
  accelerators,
  acceleratorsById,
  inferenceTechniques,
  supportNotes,
  techniqueSupportNotes,
  trainingMethods,
} from "../src/registry";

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
      const allPricing = [
        ...(a.pricing ?? []),
        ...(a.configurations ?? []).flatMap((c) => c.pricing ?? []),
      ];
      for (const p of allPricing) {
        if (p.amountUSD !== undefined) {
          expect(p.asOf, `${a.id} pricing missing asOf`).toBeDefined();
        }
      }
    }
  });
});

describe("configurations (sizes + base machines)", () => {
  test("config ids are unique within an accelerator and have exactly one base unit", () => {
    for (const a of accelerators) {
      const configs = a.configurations ?? [];
      if (configs.length === 0) continue;
      const ids = configs.map((c) => c.id);
      expect(new Set(ids).size, `${a.id} has duplicate config ids`).toBe(ids.length);
      const bases = configs.filter((c) => c.isBaseUnit);
      expect(bases.length, `${a.id} should have exactly one base configuration`).toBe(1);
    }
  });

  test("modern rentable chips expose at least one configuration", () => {
    const modern = ["tpu-v5e", "tpu-v6e", "trainium1", "inferentia2", "gaudi3", "h100-sxm"];
    for (const id of modern) {
      const a = acceleratorsById.get(id);
      expect(a, `missing ${id}`).toBeDefined();
      expect((a?.configurations ?? []).length, `${id} needs configurations`).toBeGreaterThan(0);
    }
  });

  test("host machines expose a published processor where available", () => {
    const allConfigs = accelerators.flatMap((a) => a.configurations ?? []);
    const withProc = allConfigs.filter((c) => c.host?.processor);
    // We added the host CPU for every cloud-rentable ASIC instance the vendor publishes.
    expect(withProc.length).toBeGreaterThanOrEqual(8);
    for (const c of withProc) {
      expect(typeof c.host?.processor, `${c.id} processor must be a string`).toBe("string");
      expect(
        (c.host?.processor ?? "").length,
        `${c.id} processor must be non-empty`,
      ).toBeGreaterThan(0);
    }
    const byId = (cid: string) => allConfigs.find((c) => c.id === cid);
    expect(byId("trn1.32xlarge")?.host?.processor).toMatch(/Ice Lake/);
    expect(byId("trn2.48xlarge")?.host?.processor).toMatch(/Sapphire Rapids/);
    expect(byId("inf2.48xlarge")?.host?.processor).toMatch(/EPYC/);
    expect(byId("dl1.24xlarge")?.host?.processor).toMatch(/8275/);
    expect(byId("v5p-8")?.host?.processor).toMatch(/Sapphire Rapids/);
    expect(byId("v6e-4")?.host?.processor).toMatch(/Genoa/);
    expect(byId("tpu7x-standard-4t")?.host?.processor).toMatch(/Emerald Rapids/);
  });

  test("GPU rental prices are flagged as market estimates with a provider", () => {
    for (const a of accelerators.filter((x) => x.kind === "gpu")) {
      for (const c of a.configurations ?? []) {
        for (const p of c.pricing ?? []) {
          if (p.amountUSD !== undefined && p.model === "per-gpu-hour") {
            expect(p.provider, `${a.id} ${c.id} price needs a provider`).toBeTruthy();
            expect(p.isMarketEstimate, `${a.id} ${c.id} price should be a market estimate`).toBe(
              true,
            );
          }
        }
      }
    }
  });
});

describe("configuration coverage + consistency", () => {
  test("every configuration has cited chips and a source", () => {
    for (const a of accelerators) {
      for (const c of a.configurations ?? []) {
        expect(typeof c.chips.value, `${a.id}/${c.id} chips must be a number`).toBe("number");
        expect(c.chips.value, `${a.id}/${c.id} chips must be positive`).toBeGreaterThan(0);
        expect(isCitation(c.chips.source), `${a.id}/${c.id} chips need a source`).toBe(true);
        expect(isCitation(c.source), `${a.id}/${c.id} config needs a source`).toBe(true);
      }
    }
  });

  test("every priced entry is either a real cited price or an explicit unknown", () => {
    for (const a of accelerators) {
      for (const c of a.configurations ?? []) {
        for (const p of c.pricing ?? []) {
          if (p.model === "unknown") {
            // An unpublished rate must say so and carry no amount.
            expect(p.amountUSD, `${a.id}/${c.id} unknown price must omit amount`).toBeUndefined();
            expect(p.note ?? p.provider, `${a.id}/${c.id} unknown price needs a note`).toBeTruthy();
          } else {
            // A real price needs an amount and a source. Cloud rentals also need a
            // provider; MSRP hardware list prices are provider-less by nature.
            expect(typeof p.amountUSD, `${a.id}/${c.id} priced entry needs an amount`).toBe(
              "number",
            );
            expect(isCitation(p.source), `${a.id}/${c.id} priced entry needs a source`).toBe(true);
            if (p.model !== "msrp") {
              expect(p.provider, `${a.id}/${c.id} cloud price needs a provider`).toBeTruthy();
            }
          }
        }
      }
    }
  });

  test("each accelerator with configs has exactly one base unit, and it is the smallest", () => {
    for (const a of accelerators) {
      const configs = a.configurations ?? [];
      if (configs.length === 0) continue;
      const base = configs.filter((c) => c.isBaseUnit);
      expect(base.length, `${a.id} must flag exactly one base unit`).toBe(1);
      const minChips = Math.min(...configs.map((c) => c.chips.value));
      expect(base[0]?.chips.value, `${a.id} base unit must be the smallest config`).toBe(minChips);
    }
  });

  test("per-chip-hour pricing is constant across an accelerator's slices", () => {
    for (const a of accelerators) {
      const rates = new Set<number>();
      for (const c of a.configurations ?? []) {
        for (const p of c.pricing ?? []) {
          if (p.model === "per-chip-hour" && typeof p.amountUSD === "number")
            rates.add(p.amountUSD);
        }
      }
      expect(
        rates.size,
        `${a.id} per-chip-hour rate must be one value, saw ${[...rates]}`,
      ).toBeLessThanOrEqual(1);
    }
  });

  test("modern generations expose a full size ladder (>=3 configs)", () => {
    const ladderIds = [
      "tpu-v4",
      "tpu-v5e",
      "tpu-v5p",
      "tpu-v6e",
      "tpu-v7",
      "h100-sxm",
      "h200-sxm",
      "b200-sxm",
    ];
    for (const id of ladderIds) {
      const a = acceleratorsById.get(id);
      expect(a, `${id} should exist`).toBeDefined();
      expect(
        (a?.configurations ?? []).length,
        `${id} should have >=3 configs`,
      ).toBeGreaterThanOrEqual(3);
    }
  });

  test("configuration ids are unique within each accelerator", () => {
    for (const a of accelerators) {
      const ids = (a.configurations ?? []).map((c) => c.id);
      expect(new Set(ids).size, `${a.id} has duplicate config ids: ${ids}`).toBe(ids.length);
    }
  });
});

describe("technique datasets", () => {
  test("every training method validates and is cited", () => {
    expect(trainingMethods.length).toBeGreaterThanOrEqual(4);
    for (const m of trainingMethods) {
      expect(() => TrainingMethodInfo.parse(m)).not.toThrow();
      for (const c of m.sources) expect(c.url).toMatch(URL_RE);
    }
  });

  test("every inference technique validates and is cited", () => {
    for (const i of inferenceTechniques) {
      expect(() => InferenceTechniqueInfo.parse(i)).not.toThrow();
      for (const c of i.sources) expect(c.url).toMatch(URL_RE);
    }
  });

  test("technique support notes validate, are cited, and carry an as-of date", () => {
    expect(techniqueSupportNotes.length).toBeGreaterThan(0);
    for (const n of techniqueSupportNotes) {
      expect(() => TechniqueSupportNote.parse(n)).not.toThrow();
      expect(n.source.url).toMatch(URL_RE);
      expect(n.asOf).toMatch(/^\d{4}-\d{2}-\d{2}$/);
    }
  });

  test("QLoRA is marked unsupported on each ASIC family with an alternative", () => {
    for (const fam of ["tpu", "trainium", "gaudi"]) {
      const note = techniqueSupportNotes.find(
        (n) => n.technique === "qlora" && n.target === fam && n.status === "unsupported",
      );
      expect(note, `missing qlora-unsupported note for ${fam}`).toBeDefined();
      expect(note?.nativeAlternative).toBeTruthy();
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
