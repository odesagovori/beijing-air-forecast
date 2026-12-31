import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

const api = "http://localhost:3001";

export default defineConfig({
  plugins: [react()],
  server: { proxy: { "/meta": api, "/reading": api, "/outcome": api } },
});