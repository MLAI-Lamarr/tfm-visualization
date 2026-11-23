/**
 * The regression plot's background: the model's outputs (ŷ, and for the curve its 10% / 90%
 * quantiles) at every point of a grid or line (#lib/regions.ts), filled chunk by chunk from
 * background runs of the loaded session next to the train rows, like the classification regions
 * (state/regions.svelte.ts). The grid rows' targets are unknown (NaN). A newer request stops the
 * one before.
 */
import type { InputValues } from '#lib/feeds.ts';
import { REGION_CHUNK } from '#lib/regions.ts';
import type { App } from './app.svelte.ts';

export interface SurfaceRequest {
	/** the run's input: its train rows are the context of every chunk */
	input: InputValues;
	/** the points as input rows */
	grid: number[][];
	/** outputs to fetch, each (rows, batch): one value per point */
	outputs: string[];
}

export class Surface {
	/** per fetched output, its value per point (NaN until computed) */
	values = $state.raw<Record<string, Float32Array>>({});
	done = $state(0);
	total = $state(0);
	error = $state('');

	private generation = 0;

	constructor(private app: App) {}

	get busy() {
		return this.done < this.total;
	}

	cancel() {
		this.generation += 1;
		this.total = this.done;
		this.app.cancelBackground();
	}

	async compute({ input, grid, outputs: names }: SurfaceRequest) {
		const generation = ++this.generation;
		const n = grid.length;
		const t = input.trainSize;
		const context = input.features.slice(0, t);
		const targets = input.labels.slice(0, t);
		this.values = Object.fromEntries(names.map((name) => [name, new Float32Array(n).fill(NaN)]));
		this.done = 0;
		this.total = Math.ceil(n / REGION_CHUNK);
		this.error = '';
		for (let start = 0; start < n; start += REGION_CHUNK) {
			const chunk = grid.slice(start, start + REGION_CHUNK);
			let outputs;
			try {
				outputs = await this.app.runBackground(
					{
						features: [...context, ...chunk],
						labels: [...targets, ...chunk.map(() => NaN)],
						trainSize: t,
						numClasses: input.numClasses
					},
					names
				);
			} catch (err) {
				if (generation === this.generation) {
					this.error = err instanceof Error ? err.message : String(err);
					this.total = this.done;
				}
				return;
			}
			if (generation !== this.generation) return;
			if (!outputs) {
				this.total = this.done; // overtaken (a model switch)
				return;
			}
			const next: Record<string, Float32Array> = {};
			for (const name of names) {
				const values = this.values[name].slice();
				const data = outputs[name].data;
				for (let i = 0; i < chunk.length; i++) values[start + i] = Number(data[t + i]); // batch 1
				next[name] = values;
			}
			this.values = next;
			this.done += 1;
		}
	}
}
