/**
 * Fetches the ONNX file's chunks and keeps them in the Cache API, in one cache per model and
 * file hash, so a re-exported model replaces the old one.
 */
const PREFIX = 'tfm-viz-model-';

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
	const cache = await caches.open(cacheName);
	let done = 0;
	let fromCache = true;
	const parts = await Promise.all(
		chunks.map(async (chunk) => {
			const url = `${baseUrl}/${chunk}`;
			let response = await cache.match(url);
			if (!response) {
				fromCache = false;
				response = await fetch(url);
				if (!response.ok) throw new Error(`failed to fetch ${url}: ${response.status}`);
				await cache.put(url, response.clone());
			}
			const part = await response.arrayBuffer();
			onProgress(++done, chunks.length);
			return part;
		})
	);
	const merged = new Uint8Array(parts.reduce((n, p) => n + p.byteLength, 0));
	let offset = 0;
	for (const part of parts) {
		merged.set(new Uint8Array(part), offset);
		offset += part.byteLength;
	}
	return { buffer: merged.buffer, fromCache };
}
