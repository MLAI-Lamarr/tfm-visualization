/**
 * App state: the editable input table, the model session and the latest outputs. Input
 * mutators bump `version`; in live mode a change reruns the model after a short debounce.
 */
import { loadDataset, loadIndex, loadManifest, modelUrl } from '#lib/data.ts';
import { Engine } from '#lib/engine/engine.ts';
import { buildFeeds } from '#lib/feeds.ts';
import type { Dataset, Manifest, Tensors } from '#lib/types.ts';

const DEBOUNCE_MS = 300;

export type Status = 'loading' | 'ready' | 'running' | 'error';

export interface RunResult {
	outputs: Tensors;
	ms: number;
	trainSize: number;
	rows: number;
}

/** Cell text -> value. Empty means missing (NaN); anything else must be a number. */
export function parseCell(text: string): number | null {
	if (text.trim() === '') return NaN;
	const value = Number(text);
	return Number.isFinite(value) ? value : null;
}

export class App {
	manifest = $state.raw<Manifest | null>(null);
	dataset = $state.raw<Dataset | null>(null);

	cells = $state<string[][]>([]);
	labels = $state<number[]>([]);
	trainSize = $state(0);
	version = $state(0);

	live = $state(true);
	status = $state<Status>('loading');
	progress = $state({ loaded: 0, total: 0 });
	error = $state('');
	result = $state.raw<RunResult | null>(null);
	resultVersion = $state(-1);

	// What the flow view shows
	layer = $state(0);
	head = $state(0);
	private focusTrainRow = $state(0);
	private focusTestRow = $state(-1);
	/** the stage shown enlarged, by section and stage id */
	expanded = $state<{ section: string; stage: string } | null>(null);

	private engine: Engine | null = null;
	private timer: ReturnType<typeof setTimeout> | undefined;

	get stale() {
		return this.resultVersion !== this.version;
	}

	/** The focused train row, valid for the latest result */
	get focusTrain() {
		const trainSize = this.result?.trainSize ?? 1;
		return this.focusTrainRow < trainSize ? this.focusTrainRow : 0;
	}

	/** The focused test row, valid for the latest result (default: the first test row) */
	get focusTest() {
		const { trainSize, rows } = this.result ?? { trainSize: 0, rows: 1 };
		return this.focusTestRow >= trainSize && this.focusTestRow < rows ? this.focusTestRow : trainSize;
	}

	/** Focus a row of the latest result: train rows become the focused train row, test rows the test row */
	pick(row: number) {
		if (!this.result) return;
		if (row < this.result.trainSize) this.focusTrainRow = row;
		else this.focusTestRow = row;
	}

	/** Why the current input can't be run, or '' */
	get inputProblem(): string {
		const limits = this.manifest?.view.limits;
		const dataset = this.dataset;
		if (!limits || !dataset) return '';
		if (this.cells.some((row) => row.some((c) => parseCell(c) === null))) return 'Some cells are not numbers.';
		if (dataset.feature_names.length > limits.max_features) {
			return `The model accepts at most ${limits.max_features} features.`;
		}
		if (dataset.class_names.length > limits.max_classes) {
			return `The model accepts at most ${limits.max_classes} classes.`;
		}
		if (this.trainSize < 1 || this.trainSize >= this.cells.length) return 'Need at least one train and one test row.';
		return '';
	}

	async init() {
		try {
			const index = await loadIndex();
			const [manifest, dataset] = await Promise.all([loadManifest(index.models[0]), loadDataset(index.datasets[0])]);
			this.manifest = manifest;
			this.setDataset(dataset);
			this.engine = new Engine();
			await this.engine.load(modelUrl(manifest.model), manifest, (loaded, total) => {
				this.progress = { loaded, total };
			});
			this.status = 'ready';
			await this.run();
		} catch (err) {
			this.fail(err);
		}
	}

	setDataset(dataset: Dataset) {
		this.dataset = dataset;
		const sample = dataset.samples[0];
		this.cells = sample.rows.map((row) => row.map(String));
		this.labels = [...sample.labels];
		this.trainSize = dataset.train_size;
		this.changed();
	}

	setCell(row: number, col: number, text: string) {
		this.cells[row][col] = text;
		this.changed();
	}

	setLabel(row: number, label: number) {
		this.labels[row] = label;
		this.changed();
	}

	setTrainSize(trainSize: number) {
		this.trainSize = trainSize;
		this.changed();
	}

	addRow() {
		this.cells.push(this.cells[0].map(() => ''));
		this.labels.push(-1);
		this.changed();
	}

	deleteRow(row: number) {
		this.cells.splice(row, 1);
		this.labels.splice(row, 1);
		if (row < this.trainSize) this.trainSize -= 1;
		this.changed();
	}

	setLive(live: boolean) {
		this.live = live;
		if (live && this.stale) this.schedule();
	}

	private changed() {
		this.version += 1;
		if (this.live) this.schedule();
	}

	private schedule() {
		clearTimeout(this.timer);
		this.timer = setTimeout(() => this.run(), DEBOUNCE_MS);
	}

	async run() {
		const { engine, manifest, dataset } = this;
		if (!engine || !manifest || !dataset || this.status === 'loading' || this.inputProblem) return;
		const version = this.version;
		const input = {
			features: this.cells.map((row) => row.map((c) => parseCell(c) as number)),
			labels: [...this.labels],
			trainSize: this.trainSize,
			numClasses: dataset.class_names.length
		};
		this.status = 'running';
		try {
			const result = await engine.run(buildFeeds(manifest, input));
			if (!result) return; // superseded by a newer run
			this.result = { ...result, trainSize: input.trainSize, rows: input.features.length };
			this.resultVersion = version;
			this.status = 'ready';
		} catch (err) {
			this.fail(err);
		}
	}

	private fail(err: unknown) {
		this.status = 'error';
		this.error = err instanceof Error ? err.message : String(err);
	}
}
