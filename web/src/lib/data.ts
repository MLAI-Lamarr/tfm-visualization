/** Loads what scripts/publish_web.py writes to static/data/. */
import { resolve } from '$app/paths';
import type { Dataset, Index, Manifest } from '#lib/types.ts';

/** The site's base path ('' locally, '/tfm-visualization' on GitHub Pages: paths.base in vite.config.ts) */
export const basePath = () => resolve('/').replace(/\/$/, '');

export const dataUrl = () => `${basePath()}/data`;

async function getJson<T>(path: string): Promise<T> {
	const response = await fetch(`${dataUrl()}/${path}`);
	if (!response.ok) {
		throw new Error(`${path}: ${response.status}. Run scripts/publish_web.py first.`);
	}
	return response.json();
}

export const loadIndex = () => getJson<Index>('index.json');
export const loadManifest = (model: string) => getJson<Manifest>(`models/${model}/manifest.json`);
/** A dataset preset; missing cells come as null (JSON has no NaN) and become NaN */
export async function loadDataset(name: string): Promise<Dataset> {
	const dataset = await getJson<Dataset>(`datasets/${name}.json`);
	for (const sample of dataset.samples) {
		sample.rows = sample.rows.map((row) => row.map((v) => v ?? NaN));
	}
	return dataset;
}
export const modelUrl = (model: string) => `${dataUrl()}/models/${model}`;
