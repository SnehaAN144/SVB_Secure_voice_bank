import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  plugins: [react()],
  server: {
    host: "127.0.0.1",
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": {
        target: process.env.SVB_BACKEND_URL || "http://127.0.0.1:8000",
        changeOrigin: true,
        configure(proxy) {
          proxy.on("error", (error, _request, response) => {
            if (error.code === "ECONNREFUSED" && !response.headersSent) {
              response.writeHead(503, { "Content-Type": "application/json" });
              response.end(JSON.stringify({
                detail: "The voice analysis backend is offline. Start the backend and try again.",
              }));
            }
          });
        },
      },
      "/ws": {
        target: process.env.SVB_BACKEND_URL || "ws://127.0.0.1:8000",
        ws: true,
        changeOrigin: true,
      },
    },
  },
});
