/** Local build settings. The Python composition owns same-origin delivery. */
import { defineConfig } from 'vite';

export default defineConfig({
  esbuild: { jsx: 'automatic' },
  build: { sourcemap: false, emptyOutDir: false },
});
