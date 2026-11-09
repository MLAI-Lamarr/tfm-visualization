/**
 * Fetches the ONNX file's chunks and keeps them in the Cache API, in one cache per model and
 * file hash, so a re-exported model replaces the old one. The merged file must have the
 * manifest's sha256: chunks from the network are cached only after that check, and a cached
 * copy that fails it is dropped and fetched again once.
 */
const PREFIX = 'tfm-viz-model-';

export class ModelIntegrityError extends Error {}

/** sha256 of the bytes as lowercase hex, like Python's hexdigest() */
export async function sha256Hex(data: Uint8Array<ArrayBuffer>): Promise<string> {
	const digest = new Uint8Array(await crypto.subtle.digest('SHA-256', data));
	return Array.from(digest, (b) => b.toString(16).padStart(2, '0')).join('');
}

export async function fetchModel(
	baseUrl: string,
	chunks: string[],
	model: string,
	hash: string,
	onProgress: (loaded: number, total: number) => void
): Promise<{ buffer: ArrayBuffer; fromCache: boolean }> {
	const modelPrefix = `${PREFIX}${model}@`;
	const cacheName = modelPrefix + hash;
	for (const name of await caches.keys()) {
		if (name.startsWith(modelPrefix) && name !== cacheName) await caches.delete(name);
	}
	for (const useCache of [true, false]) {
		const cache = await caches.open(cacheName);
		const parts = await fetchParts(baseUrl, chunks, useCache ? cache : null, onProgress);
		const merged = concat(parts.map((p) => p.data));
		const got = await sha256Hex(merged);
		if (got === hash) {
			for (const part of parts) {
				if (!part.fromCache) await cache.put(part.url, new Response(part.data));
			}
			return { buffer: merged.buffer, fromCache: parts.every((p) => p.fromCache) };
		}
		await caches.delete(cacheName);
		// a network-only attempt that fails is final; a cached copy gets one fresh download
		if (!parts.some((p) => p.fromCache)) {
			throw new ModelIntegrityError(`the model file ${model} has sha256 ${got}, the manifest expects ${hash}`);
		}
	}
	throw new Error('unreachable');
}

interface Part {
	url: string;
	data: ArrayBuffer;
	fromCache: boolean;
}

/** Every chunk, from `cache` when it has it (null: only the network, bypassing the HTTP cache) */
async function fetchParts(
	baseUrl: string,
	chunks: string[],
	cache: Cache | null,
	onProgress: (loaded: number, total: number) => void
): Promise<Part[]> {
	let done = 0;
	return Promise.all(
		chunks.map(async (chunk) => {
			const url = `${baseUrl}/${chunk}`;
			let response = cache ? await cache.match(url) : undefined;
			const fromCache = response !== undefined;
			if (!response) {
				response = await fetch(url, cache ? {} : { cache: 'no-store' });
				if (!response.ok) throw new Error(`failed to fetch ${url}: ${response.status}`);
			}
			const data = await response.arrayBuffer();
			onProgress(++done, chunks.length);
			return { url, data, fromCache };
		})
	);
}

function concat(parts: ArrayBuffer[]): Uint8Array<ArrayBuffer> {
	const merged = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
	let offset = 0;
	for (const part of parts) {
		merged.set(new Uint8Array(part), offset);
		offset += part.byteLength;
	}
	return merged;
}
