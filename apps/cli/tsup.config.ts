import { defineConfig } from "tsup";

export default defineConfig({
  entry: ["src/index.ts"],
  format: ["esm"],
  target: "node20",
  platform: "node",
  clean: true,
  dts: false,
  sourcemap: false,
  // Bundle the workspace packages (their exports point to TypeScript source).
  noExternal: [/^@will-it-asic\//],
  banner: { js: "#!/usr/bin/env node" },
});
