/**
 * App state: the input (a dataset preset's pre-drawn sample and the train/test split), the
 * model session and the latest outputs. Input mutators bump `version`; in live mode a change
 * reruns the model after a short debounce. Imported CSV datasets live in IndexedDB
 * (#lib/datasets/store.ts) and are listed after the published ones.
 */
import { loadDataset, loadIndex, loadManifest, modelUrl } from '#lib/data.ts';
import { importedDataset, importedId, importedName } from '#lib/datasets/spec.ts';
import { deleteImport, getImport, listImports, putImport, type StoredImport } from '#lib/datasets/store.ts';
import { Engine } from '#lib/engine/engine.ts';
import { buildFeeds } from '#lib/feeds.ts';
import type { RowTarget } from '#lib/rowview.ts';
import type { Dataset, DatasetEntry, Manifest, Stage, Tensors } from '#lib/types.ts';
import { SECTION_VIEW } from '#lib/view.ts';

const DEBOUNCE_MS = 300;
/** Rows shown on each side of the train/test border while the rest is collapsed */
export const BORDER_ROWS = 10;

export type Status = 'loading' | 'ready' | 'running' | 'error';

export interface RunResult {
	outputs: Tensors;
	ms: number;
	trainSize: number;
	rows: number;
}

/** A line of the collapsed row list: a row, the train/test border, or the collapsed (or expanded) rest of one side */
export type RowLine =
	| { kind: 'row'; row: number }
	| { kind: 'border' }
	| { kind: 'gap'; side: 'train' | 'test'; count: number; expanded: boolean };

/** What the import dialog opens with: a dropped file, or a stored import to edit */
export type ImportRequest = { file?: File; edit?: StoredImport };

const importEntry = (record: StoredImport): DatasetEntry => ({
	name: importedName(record.id),
	title: record.spec.title,
	group: 'imported'
});

export class App {
	manifest = $state.raw<Manifest | null>(null);
	dataset = $state.raw<Dataset | null>(null);
	datasets = $state.raw<DatasetEntry[]>([]);
	/** the import dialog; null = closed */
	importing = $state.raw<ImportRequest | null>(null);

	sample = $state(0);
	trainSize = $state(0);
	version = $state(0);

	// What the input table shows
	expandedTrain = $state(false);
	expandedTest = $state(false);
	expandedFeatures = $state(false);

	live = $state(true);
	status = $state<Status>('loading');
	progress = $state({ loaded: 0, total: 0 });
	error = $state('');
	result = $state.raw<RunResult | null>(null);
	resultVersion = $state(-1);

	// What the flow view shows
	layer = $state(0);
	head = $state(0);
	/** the row under the pointer, anywhere in the flow */
	hover = $state<number | null>(null);
	/** the row clicked last; null = the first test row */
	pinned = $state<number | null>(null);
	/** the stage whose view the row was pinned in, if any (e.g. the attention matrix: value arrows) */
	pinnedFrom = $state.raw<Stage | null>(null);
	/** sections shown as one summary column, by id */
	collapsed = $state<Record<string, boolean>>({});
	/** the stage shown enlarged, by section and stage id */
	expanded = $state<{ section: string; stage: string } | null>(null);
	/** the stage whose computation for the pinned row is shown in the row dialog */
	inspected = $state.raw<RowTarget | null>(null);

	private engine: Engine | null = null;
	private timer: ReturnType<typeof setTimeout> | undefined;

	get stale() {
		return this.resultVersion !== this.version;
	}

	get rows(): number[][] {
		return this.dataset?.samples[this.sample].rows ?? [];
	}

	get labels(): number[] {
		return this.dataset?.samples[this.sample].labels ?? [];
	}

	/** The rows as listed: BORDER_ROWS on each side of the split, the rest collapsed unless expanded (derived:
	 * the same array until they change, so hovering a row doesn't redraw the columns) */
	rowLines = $derived.by((): RowLine[] => {
		const n = this.rows.length;
		const first = Math.max(0, this.trainSize - BORDER_ROWS);
		const last = Math.min(n, this.trainSize + BORDER_ROWS);
		const lines: RowLine[] = [];
		const range = (from: number, to: number) => {
			for (let row = from; row < to; row++) lines.push({ kind: 'row', row });
		};
		if (first > 0) {
			lines.push({ kind: 'gap', side: 'train', count: first, expanded: this.expandedTrain });
			if (this.expandedTrain) range(0, first);
		}
		range(first, this.trainSize);
		lines.push({ kind: 'border' });
		range(this.trainSize, last);
		if (last < n) {
			if (this.expandedTest) range(last, n);
			lines.push({ kind: 'gap', side: 'test', count: n - last, expanded: this.expandedTest });
		}
		return lines;
	});

	/** The focused row: the pinned one, else the first test row of the latest result */
	get focus() {
		const { trainSize, rows } = this.result ?? { trainSize: 0, rows: 1 };
		return this.pinned !== null && this.pinned < rows ? this.pinned : trainSize;
	}

	/** Pin a row, in the view of stage `from` if given; clicking the pinned row again keeps it pinned */
	pick(row: number, from: Stage | null = null) {
		this.pinned = row;
		this.pinnedFrom = from;
	}

	/** Pin a row (no toggle) and show how `target` computed it in the row dialog */
	inspect(row: number, target: RowTarget) {
		this.pinned = row;
		this.pinnedFrom = null;
		if (target.layer !== null) this.layer = target.layer;
		this.inspected = target;
	}

	/** Pin the row `delta` rows from the focused one, clamped to the rows */
	step(delta: number) {
		const rows = this.result?.rows ?? 0;
		this.pinned = Math.min(Math.max(this.focus + delta, 0), rows - 1);
		this.pinnedFrom = null;
	}

	/** Show or hide the rows of one side's gap */
	toggleGap(side: 'train' | 'test') {
		if (side === 'train') this.expandedTrain = !this.expandedTrain;
		else this.expandedTest = !this.expandedTest;
	}

	/** Why the current input can't be run, or '' */
	get inputProblem(): string {
		const limits = this.manifest?.structure.limits;
		const dataset = this.dataset;
		if (!limits || !dataset) return '';
		if (dataset.feature_names.length > limits.max_features) {
			return `The model accepts at most ${limits.max_features} features.`;
		}
		if (dataset.class_names.length > limits.max_classes) {
			return `The model accepts at most ${limits.max_classes} classes.`;
		}
		if (this.trainSize < 1 || this.trainSize >= this.rows.length) return 'Need at least one train and one test row.';
		return '';
	}

	async init() {
		try {
			const index = await loadIndex();
			const [manifest, dataset] = await Promise.all([loadManifest(index.models[0]), loadDataset(index.datasets[0].name)]);
			this.manifest = manifest;
			this.collapsed = Object.fromEntries(manifest.structure.sections.map((s) => [s.id, SECTION_VIEW[s.role].collapsed]));
			this.datasets = [...index.datasets, ...(await this.storedImports()).map(importEntry)];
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
		this.sample = 0;
		this.trainSize = dataset.train_size;
		this.changed();
	}

	async selectDataset(name: string) {
		if (name === this.dataset?.name) return;
		try {
			const id = importedId(name);
			if (id === null) {
				this.setDataset(await loadDataset(name));
				return;
			}
			const record = await getImport(id);
			if (!record) throw new Error(`the imported dataset ${name} is gone`);
			this.setDataset(importedDataset(record.id, record.spec, record.text));
		} catch (err) {
			this.fail(err);
		}
	}

	/** The stored imports; none if this browser's storage is unavailable */
	private async storedImports(): Promise<StoredImport[]> {
		try {
			return await listImports();
		} catch (err) {
			console.warn('imported datasets unavailable:', err);
			return [];
		}
	}

	/** The stored import of the dataset shown, if it is one */
	async currentImport(): Promise<StoredImport | undefined> {
		const id = this.dataset && importedId(this.dataset.name);
		return id === null || id === undefined ? undefined : getImport(id);
	}

	/** Store an import (new or edited) and show it */
	async saveImport(record: StoredImport) {
		await putImport(record);
		const entry = importEntry(record);
		const at = this.datasets.findIndex((d) => d.name === entry.name);
		this.datasets = at < 0 ? [...this.datasets, entry] : this.datasets.with(at, entry);
		this.setDataset(importedDataset(record.id, record.spec, record.text));
		this.importing = null;
	}

	/** Delete an import; if it is shown, switch to the first dataset */
	async removeImport(id: string) {
		await deleteImport(id);
		const name = importedName(id);
		this.datasets = this.datasets.filter((d) => d.name !== name);
		if (this.dataset?.name === name) await this.selectDataset(this.datasets[0].name);
	}

	/** Step to the dataset's next pre-drawn sample */
	resample() {
		if (!this.dataset) return;
		this.sample = (this.sample + 1) % this.dataset.samples.length;
		this.changed();
	}

	/** Move the train/test border; clamped so both sides keep at least one row */
	setTrainSize(trainSize: number) {
		const clamped = Math.min(Math.max(Math.round(trainSize), 1), this.rows.length - 1);
		if (clamped === this.trainSize) return;
		this.trainSize = clamped;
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
			features: this.rows,
			labels: this.labels,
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
