import { defineConfig } from "vite";

// base "./" keeps asset URLs relative so the static build works from any path
// (GitHub Pages project sites, a plain file server, ...).
export default defineConfig({ base: "./", build: { target: "es2022", outDir: "dist" } });
