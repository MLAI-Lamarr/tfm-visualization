import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { fetchModel, ModelIntegrityError, sha256Hex } from './chunks.ts';

/** In-memory Cache API: cache name -> url -> bytes */
function fakeCaches(store: Map<string, Map<string, ArrayBuffer>>) {
	const open = async (name: string) => {
		if (!store.has(name)) store.set(name, new Map());
		const entries = store.get(name)!;
		return {
			match: async (url: string) => (entries.has(url) ? new Response(entries.get(url)!.slice(0)) : undefined),
			put: async (url: string, response: Response) => void entries.set(url, await response.arrayBuffer())
		};
	};
	return { keys: async () => [...store.keys()], open, delete: async (name: string) => store.delete(name) };
}

const bytes = (text: string) => new TextEncoder().encode(text);
const FILE = { 'm.onnx.part0': 'hello ', 'm.onnx.part1': 'world' };
const HASH = 'b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9'; // sha256('hello world')

describe('fetchModel', () => {
	let store: Map<string, Map<string, ArrayBuffer>>;
	let served: Record<string, string>;
	let fetches: string[];

	beforeEach(() => {
		store = new Map();
		served = { ...FILE };
		fetches = [];
		vi.stubGlobal('caches', fakeCaches(store));
		vi.stubGlobal('fetch', async (url: string) => {
			fetches.push(url);
			const name = url.split('/').pop()!;
			return name in served ? new Response(bytes(served[name])) : new Response(null, { status: 404 });
		});
	});
	afterEach(() => vi.unstubAllGlobals());

	const load = () => fetchModel('/data', Object.keys(FILE), 'm', HASH, () => {});

	it('hashes like Python', async () => {
		expect(await sha256Hex(bytes('hello world'))).toBe(HASH);
	});

	it('merges the chunks, caches them after the check and reads them from the cache next time', async () => {
		const first = await load();
		expect(new TextDecoder().decode(first.buffer)).toBe('hello world');
		expect(first.fromCache).toBe(false);
		expect([...store.get(`tfm-viz-model-m@${HASH}`)!.keys()]).toEqual(['/data/m.onnx.part0', '/data/m.onnx.part1']);
		fetches = [];
		expect((await load()).fromCache).toBe(true);
		expect(fetches).toEqual([]);
	});

	it('rejects a download with the wrong hash and caches nothing', async () => {
		served['m.onnx.part1'] = 'w0rld';
		await expect(load()).rejects.toThrow(ModelIntegrityError);
		expect(store.has(`tfm-viz-model-m@${HASH}`)).toBe(false);
	});

	it('drops a corrupted cached copy and downloads it again', async () => {
		store.set(`tfm-viz-model-m@${HASH}`, new Map([['/data/m.onnx.part0', bytes('HELLO ').buffer]]));
		const result = await load();
		expect(new TextDecoder().decode(result.buffer)).toBe('hello world');
		expect(result.fromCache).toBe(false);
		expect(fetches.filter((u) => u.endsWith('part0'))).toHaveLength(1);
		expect(new TextDecoder().decode(store.get(`tfm-viz-model-m@${HASH}`)!.get('/data/m.onnx.part0'))).toBe('hello ');
	});
});
