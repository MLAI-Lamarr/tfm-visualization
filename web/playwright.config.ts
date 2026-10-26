import { defineConfig } from '@playwright/test';

export default defineConfig({
	webServer: { command: 'npm run build && npm run preview', port: 4173, timeout: 180_000 },
	testMatch: '**/*.e2e.{ts,js}',
	timeout: 300_000,
	// tall enough that dragging the split border (36 px rows) stays inside the viewport
	use: { browserName: 'chromium', viewport: { width: 1280, height: 1000 } }
});
