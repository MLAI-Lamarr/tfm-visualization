/** Loads what scripts/publish_web.py writes to static/data/. */
import type { Dataset, Index, Manifest } from '#lib/types.ts';

export const DATA_URL = '/data';

async function getJson<T>(path: string): Promise<T> {
	const response = await fetch(`${DATA_URL}/${path}`);
	if (!response.ok) {
		throw new Error(`${path}: ${response.status}. Run scripts/publish_web.py first.`);
	}
	return response.json();
}

export const loadIndex = () => getJson<Index>('index.json');
export const loadManifest = (model: string) => getJson<Manifest>(`models/${model}/manifest.json`);
export const loadDataset = (name: string) => getJson<Dataset>(`datasets/${name}.json`);
export const modelUrl = (model: string) => `${DATA_URL}/models/${model}`;
