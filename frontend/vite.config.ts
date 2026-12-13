import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';
import { env } from 'node:process';

const backend = env.CHESS_WEB_BACKEND ?? 'http://127.0.0.1:8000';

export default defineConfig({
  plugins: [react()],
  define: { 'import.meta.env.VITE_DATASET_API_PREFIX': JSON.stringify('/dataset-api') },
  server: { fs: { allow: ['..'] }, port: 5173, proxy: { '/api': backend, '/dataset-api': backend } },
});
