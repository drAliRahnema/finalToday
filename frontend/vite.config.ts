import tailwindcss from '@tailwindcss/vite';
import react from '@vitejs/plugin-react';
import { defineConfig, loadEnv } from 'vite';

// During development `/api` is proxied to the FastAPI backend (port 8010).
// In production the backend serves the built `dist/` folder itself.
export default defineConfig(({ mode }) => ({
  plugins: [react(), tailwindcss()],
  server: {
    port: 5173,
    proxy: {
      '/api': {
        target: loadEnv(mode, process.cwd(), 'VITE_').VITE_API_PROXY || 'http://127.0.0.1:8010',
        changeOrigin: true,
      },
    },
  },
  preview: { port: 4173 },
  build: { outDir: 'dist', sourcemap: false },
}));
