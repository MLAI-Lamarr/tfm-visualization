/// <reference types="vitest/config" />
import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import { copyFileSync, mkdirSync } from 'node:fs';
import { defineConfig, type Connect, type Plugin } from 'vite';

// onnxruntime-web loads its WASM runtime at run time from env.wasm.wasmPaths (<base>/ort/).
const ORT_FILES = ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'];

// Base path of the site: '' locally, '/tfm-visualization' for GitHub Pages (set by the workflow).
const BASE_PATH = (process.env.BASE_PATH ?? '').replace(/\/$/, '') as '' | `/${string}`;

function copyRuntime(): Plugin {
	return {
		name: 'copy-runtime',
		buildStart() {
			mkdirSync('static/ort', { recursive: true });
			for (const file of ORT_FILES) {
				copyFileSync(`node_modules/onnxruntime-web/dist/${file}`, `static/ort/${file}`);
			}
			// GitHub Pages sends no COOP/COEP headers: this service worker adds them (a no-op where the server does)
			copyFileSync('node_modules/coi-serviceworker/coi-serviceworker.min.js', 'static/coi-serviceworker.js');
		}
	};
}

// Cross-origin isolation enables SharedArrayBuffer, so onnxruntime can use several threads.
// Set by middleware: SvelteKit's dev and preview servers ignore server.headers / preview.headers.
function crossOriginIsolation(): Plugin {
	const isolate: Connect.NextHandleFunction = (_req, res, next) => {
		res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
		res.setHeader('Cross-Origin-Embedder-Policy', 'require-corp');
		next();
	};
	return {
		name: 'cross-origin-isolation',
		configureServer: (server) => void server.middlewares.use(isolate),
		configurePreviewServer: (server) => void server.middlewares.use(isolate)
	};
}

export default defineConfig({
	plugins: [
		copyRuntime(),
		crossOriginIsolation(),
		sveltekit({
			compilerOptions: {
				// Force runes mode for the project, except for libraries. Can be removed in svelte 6.
				runes: ({ filename }) =>
					filename.split(/[/\\]/).includes('node_modules') ? undefined : true
			},
			adapter: adapter(),
			paths: { base: BASE_PATH }
		})
	],
	worker: { format: 'es' },
	// vitest: unit tests of plain TypeScript modules (src/**/*.test.ts); Playwright runs tests/*.e2e.ts
	test: { include: ['src/**/*.test.ts'], environment: 'node' }
});
