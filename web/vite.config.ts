import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vitejs.dev/config/
export default defineConfig({
  plugins: [react()],
  server: {
    // Forward frontend API calls to the existing Flask inference service.
    proxy: {
      '/predict': 'http://127.0.0.1:5000',
      '/precomputed': 'http://127.0.0.1:5000',
      '/health': 'http://127.0.0.1:5000',
      '/heatmap': 'http://127.0.0.1:5000',
    },
  },
})
