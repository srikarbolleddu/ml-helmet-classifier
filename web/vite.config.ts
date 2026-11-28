import react from "@vitejs/plugin-react";
import { defineConfig } from "vite";

// Served from https://srikarbolleddu.github.io/ml-helmet-classifier/
export default defineConfig({
  base: "./",
  plugins: [react()],
});
