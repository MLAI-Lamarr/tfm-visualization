/**
 * The plot's decision regions: the model's prediction at every point of a REGION_RES² grid over two
 * features (#lib/regions.ts builds the grid), filled chunk by chunk from background runs of the
 * loaded session that fetch only the class probabilities (and the prediction, for the final
 * decoder). A newer request (another result, axes, layer or slice) stops the one before.
 */
import type { InputValues } from '#lib/feeds.ts';
import { REGION_CHUNK } from '#lib/regions.ts';
import type { App } from './app.svelte.ts';

export interface RegionRequest {
	/** the run's input: its train rows are the context of every chunk */
	input: InputValues;
	/** the grid as input rows (#lib/regions.ts gridRows) */
	grid: number[][];
	/** the class probabilities output, (rows, batch, classes) */
	probs: string;
	/** the predicted class output, (rows, batch); null = the largest probability (a probe's, display only) */
	pred: string | null;
}

export class Regions {
	/** predicted class per grid point, -1 until computed */
	pred = $state.raw(new Int16Array(0));
	/** the predicted class's probability per grid point */
	confidence = $state.raw(new Float32Array(0));
	/** chunks done / all */
	done = $state(0);
	total = $state(0);
	error = $state('');

	private generation = 0;

	constructor(private app: App) {}

	get busy() {
		return this.done < this.total;
	}

	/** Stop the current computation (its waiting run is dropped) */
	cancel() {
		this.generation += 1;
		this.total = this.done;
		this.app.cancelBackground();
	}

	async compute({ input, grid, probs, pred }: RegionRequest) {
		const generation = ++this.generation;
		const n = grid.length;
		const t = input.trainSize;
		const context = input.features.slice(0, t);
		const labels = input.labels.slice(0, t);
		this.pred = new Int16Array(n).fill(-1);
		this.confidence = new Float32Array(n);
		this.done = 0;
		this.total = Math.ceil(n / REGION_CHUNK);
		this.error = '';
		for (let start = 0; start < n; start += REGION_CHUNK) {
			const chunk = grid.slice(start, start + REGION_CHUNK);
			const fetches = pred ? [probs, pred] : [probs];
			let outputs;
			try {
				outputs = await this.app.runBackground(
					{
						features: [...context, ...chunk],
						labels: [...labels, ...chunk.map(() => -1)],
						trainSize: t,
						numClasses: input.numClasses
					},
					fetches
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
			const p = outputs[probs];
			const width = p.dims[2];
			const classes = input.numClasses;
			const nextPred = this.pred.slice();
			const nextConfidence = this.confidence.slice();
			for (let i = 0; i < chunk.length; i++) {
				const base = (t + i) * width; // batch 1
				let k: number;
				if (pred) {
					k = Number(outputs[pred].data[t + i]);
				} else {
					k = 0;
					for (let c = 1; c < classes; c++) if (p.data[base + c] > p.data[base + k]) k = c;
				}
				nextPred[start + i] = k;
				nextConfidence[start + i] = Number(p.data[base + k]);
			}
			this.pred = nextPred;
			this.confidence = nextConfidence;
			this.done += 1;
		}
	}
}
