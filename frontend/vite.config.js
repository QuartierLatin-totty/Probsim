import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// In development the Flask API runs on :5000; the proxy keeps everything same-origin (no CORS).
export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/api": "http://localhost:5000" } },
});
