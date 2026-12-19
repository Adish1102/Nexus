import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// Task 7.1 Q1/Q3: dev server proxies the API so the browser sees a single
// origin (no CORS in dev); production is served straight from frontend/dist
// by FastAPI. Proxy targets the default NEXUS_API_PORT.
export default defineConfig({
  plugins: [react()],
  build: {
    outDir: "dist",
    sourcemap: false,
  },
  server: {
    port: 5173,
    proxy: {
      "/api": "http://127.0.0.1:8000",
      "/health": "http://127.0.0.1:8000",
    },
  },
});
