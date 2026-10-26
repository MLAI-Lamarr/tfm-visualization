/**
 * Main-thread handle on the worker. Runs are serialized: while one runs, only the newest
 * request waits; older waiting requests resolve to null (superseded).
 */
import type { Manifest, Tensors } from '#lib/types.ts';
import type { RequestBody, Response } from './protocol.ts';

type RunResult = { outputs: Tensors; ms: number };

export class Engine {
	private worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
	private nextId = 0;
	private pending = new Map<number, { resolve: (r: Response) => void; onProgress?: (l: number, t: number) => void }>();
	private running = false;
	private queued: { feeds: Tensors; resolve: (r: RunResult | null) => void; reject: (e: Error) => void } | null = null;

	constructor() {
		this.worker.onmessage = ({ data }: MessageEvent<Response>) => {
			const entry = this.pending.get(data.id);
			if (!entry) return;
			if (data.type === 'progress') {
				entry.onProgress?.(data.loaded, data.total);
				return;
			}
			this.pending.delete(data.id);
			entry.resolve(data);
		};
	}

	private request(msg: RequestBody, onProgress?: (l: number, t: number) => void): Promise<Response> {
		const id = this.nextId++;
		return new Promise((resolve) => {
			this.pending.set(id, { resolve, onProgress });
			this.worker.postMessage({ ...msg, id });
		});
	}

	async load(baseUrl: string, manifest: Manifest, onProgress: (loaded: number, total: number) => void) {
		const response = await this.request(
			{
				type: 'load',
				baseUrl,
				chunks: manifest.chunks,
				model: manifest.model,
				hash: manifest.onnx_sha256,
				wasmPaths: '/ort/'
			},
			onProgress
		);
		if (response.type === 'error') throw new Error(response.message);
		return response.type === 'loaded' && response.fromCache;
	}

	run(feeds: Tensors): Promise<RunResult | null> {
		return new Promise((resolve, reject) => {
			this.queued?.resolve(null);
			this.queued = { feeds, resolve, reject };
			this.drain();
		});
	}

	private async drain() {
		if (this.running || !this.queued) return;
		const { feeds, resolve, reject } = this.queued;
		this.queued = null;
		this.running = true;
		const response = await this.request({ type: 'run', feeds });
		this.running = false;
		if (response.type === 'result') resolve({ outputs: response.outputs, ms: response.ms });
		else reject(new Error(response.type === 'error' ? response.message : 'unexpected response'));
		this.drain();
	}
}
