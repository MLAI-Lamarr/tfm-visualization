/// <reference types="vitest/config" />
import adapter from '@sveltejs/adapter-static';
import { sveltekit } from '@sveltejs/kit/vite';
import { copyFileSync, mkdirSync } from 'node:fs';
import { defineConfig, type Connect, type Plugin } from 'vite';

// onnxruntime-web loads its WASM runtime at run time from env.wasm.wasmPaths (/ort/).
const ORT_FILES = ['ort-wasm-simd-threaded.mjs', 'ort-wasm-simd-threaded.wasm'];

function copyOrtRuntime(): Plugin {
	return {
		name: 'copy-ort-runtime',
		buildStart() {
			mkdirSync('static/ort', { recursive: true });
			for (const file of ORT_FILES) {
				copyFileSync(`node_modules/onnxruntime-web/dist/${file}`, `static/ort/${file}`);
			}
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
		copyOrtRuntime(),
		crossOriginIsolation(),
		sveltekit({
			compilerOptions: {
				// Force runes mode for the project, except for libraries. Can be removed in svelte 6.
				runes: ({ filename }) =>
					filename.split(/[/\\]/).includes('node_modules') ? undefined : true
			},
			adapter: adapter()
		})
	],
	worker: { format: 'es' },
	// vitest: unit tests of plain TypeScript modules (src/**/*.test.ts); Playwright runs tests/*.e2e.ts
	test: { include: ['src/**/*.test.ts'], environment: 'node' }
});
