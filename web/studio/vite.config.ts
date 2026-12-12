import { defineConfig, loadEnv } from "vite";
import react from "@vitejs/plugin-react";

const isolationHeaders = {
  "Cross-Origin-Opener-Policy": "same-origin",
  "Cross-Origin-Embedder-Policy": "require-corp",
};

export default defineConfig(({ mode }) => {
  // Merge .env.[mode] files with the process environment (process env wins).
  const env = { ...loadEnv(mode, process.cwd(), ""), ...process.env };
  const apiTarget = env.VITE_API_TARGET || "http://127.0.0.1:8000";
  // Public base path the Studio is served under, e.g. "/upsidemd/". Must end with "/".
  const base = (env.VITE_BASE_PATH || "/").replace(/\/?$/, "/");

  const proxy: Record<string, { target: string; changeOrigin: boolean; rewrite?: (p: string) => string }> = {
    "/v1": { target: apiTarget, changeOrigin: true },
    "/health": { target: apiTarget, changeOrigin: true },
  };
  // When the API lives under a path prefix (e.g. VITE_API_BASE=/upsidemd/api), proxy that prefix
  // too and strip it, so `vite preview --mode cbases` rehearses the prefixed deployment locally.
  const apiBase = (env.VITE_API_BASE || "").replace(/\/+$/, "");
  if (apiBase.startsWith("/")) {
    proxy[apiBase] = {
      target: apiTarget,
      changeOrigin: true,
      rewrite: (p: string) => p.slice(apiBase.length) || "/",
    };
  }

  return {
    base,
    plugins: [react()],
    worker: { format: "es" as const },
    server: { headers: isolationHeaders, proxy },
    preview: { headers: isolationHeaders, proxy },
  };
});
