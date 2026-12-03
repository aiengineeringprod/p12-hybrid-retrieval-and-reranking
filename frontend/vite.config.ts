import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// The API upstream is configurable so the same build can run against Compose (api:8000) or a local backend.
const upstream = process.env.P12_API_UPSTREAM || "http://127.0.0.1:8000";
const proxy = Object.fromEntries(
  ["/api", "/health", "/openapi.json", "/docs", "/metrics", "/redoc"].map((path) => [path, upstream]),
);

export default defineConfig({
  plugins: [react()],
  server: { proxy },
  preview: { proxy },
});
