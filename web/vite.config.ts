import { defineConfig } from "vite"
import react from "@vitejs/plugin-react"

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    proxy: { "/api": { target: process.env.NP_API ?? "http://127.0.0.1:18432", changeOrigin: false } },
  },
  build: {
    target: "es2022",
    rollupOptions: { output: { manualChunks: { react: ["react", "react-dom/client"] } } },
  },
})
