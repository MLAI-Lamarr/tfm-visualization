/// <reference lib="webworker" />
/** Runs the model's ONNX graph off the main thread: 'load' (again to switch models), then 'run' per input change
 * (optionally only some outputs). */
import * as ort from 'onnxruntime-web/wasm';
import type { Tensors } from '#lib/types.ts';
import { fetchModel } from './chunks.ts';
import type { Request, Response } from './protocol.ts';

let session: ort.InferenceSession | null = null;
/** the latest 'load': an older one that finishes later must not replace its session */
let latestLoad = -1;

const post = (message: Response, transfer: Transferable[] = []) => self.postMessage(message, transfer);

self.onmessage = async ({ data: msg }: MessageEvent<Request>) => {
	try {
		if (msg.type === 'load') {
			latestLoad = msg.id;
			ort.env.wasm.wasmPaths = msg.wasmPaths;
			ort.env.wasm.numThreads = self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency) : 1;
			const { buffer, fromCache } = await fetchModel(msg.baseUrl, msg.chunks, msg.model, msg.hash, (loaded, total) =>
				post({ type: 'progress', id: msg.id, loaded, total })
			);
			if (msg.id !== latestLoad) {
				post({ type: 'loaded', id: msg.id, fromCache }); // overtaken by a newer load
				return;
			}
			await session?.release(); // switching models: free the previous one
			session = null;
			const created = await ort.InferenceSession.create(buffer, { executionProviders: ['wasm'] });
			if (msg.id !== latestLoad) {
				await created.release();
			} else {
				session = created;
			}
			post({ type: 'loaded', id: msg.id, fromCache });
		} else if (msg.type === 'run') {
			if (!session) throw new Error('model not loaded');
			const feeds: Record<string, ort.Tensor> = {};
			for (const [name, t] of Object.entries(msg.feeds)) feeds[name] = new ort.Tensor(t.type, t.data, t.dims);
			const start = performance.now();
			// only the outputs asked for (all if none): the others are neither copied nor sent
			const results = msg.fetches ? await session.run(feeds, msg.fetches) : await session.run(feeds);
			const ms = performance.now() - start;
			const outputs: Tensors = {};
			const transfer: Transferable[] = [];
			for (const [name, t] of Object.entries(results)) {
				const data = t.data as Float32Array | BigInt64Array | Uint8Array;
				outputs[name] = { type: t.type as Tensors[string]['type'], dims: [...t.dims], data };
				transfer.push(data.buffer);
				t.dispose();
			}
			post({ type: 'result', id: msg.id, outputs, ms }, transfer);
		}
	} catch (err) {
		post({ type: 'error', id: msg.id, message: err instanceof Error ? err.message : String(err) });
	}
};
