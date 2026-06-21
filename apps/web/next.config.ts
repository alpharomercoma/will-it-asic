import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  // The workspace packages export TypeScript source; let Next transpile them.
  transpilePackages: ["@will-it-asic/core", "@will-it-asic/data", "@will-it-asic/hf"],
  experimental: {
    optimizePackageImports: ["@will-it-asic/data"],
  },
};

export default nextConfig;
