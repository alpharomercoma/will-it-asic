# Contributing to will-it-asic

Thanks for helping build the central, **vendor-neutral**, **factual** reference for AI ASICs. The
single most valuable contribution is accurate, **cited** hardware data.

## Ground rules

1. **Every spec needs a source.** No exceptions. The data schema wraps spec values in `Cited<T>`, and
   `packages/data` has a test that fails if any required spec lacks a valid source URL. Prefer the
   vendor's own documentation/datasheet. If you must use a third party (e.g. cloud GPU rental prices,
   which vendors don't publish centrally), say so and date it.
2. **Quote the source.** Each `Citation` has an optional `quote` field — paste the sentence/number you
   read. This lets reviewers confirm the value matches the source without re-deriving it.
3. **Dense over sparse.** For compute throughput, record the **dense** number as primary; put any
   sparsity (e.g. NVIDIA 2:4) figure in the optional `sparse` field. Never mix them.
4. **Be explicit about units.** Memory in GB vs GiB, per-chip vs per-system, per-core vs per-chip —
   these differ across vendors. Normalize to **per-chip** and note the unit.
5. **Vendor-neutral tone.** No marketing language. State what the docs state.

## Add a new accelerator (one file)

1. Copy an existing file in `packages/data/src/accelerators/<vendor>/` as a template.
2. Fill in the `Accelerator` object. Required cited fields will be type-checked.
3. Give it a stable, lowercase `id` (e.g. `tpu-v5e`, `trainium2`, `h100-sxm`).
4. The registry auto-discovers files — no import to edit.
5. Run `pnpm --filter @will-it-asic/data test`. Green = your data validates and is fully cited.

```bash
pnpm --filter @will-it-asic/data test
pnpm typecheck
```

## Add or update a model support note

Compiler/framework support changes release-to-release. Curated, cited notes in
`packages/data/src/support/` override the engine's heuristic for specific popular models. Add the
`SupportNote` with a `status`, a `source`, and an `asOfISO` date.

## Code

- TypeScript, strict, ESM.
- The `core` engine must stay **pure** — no React/Next/fs imports.
- Tests-first for engine logic (Vitest). Run `pnpm test` and `pnpm lint` before opening a PR.
