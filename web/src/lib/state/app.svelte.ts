/**
 * App state: the model (one of index.json's, ?model= in the URL), the input (a dataset preset's
 * pre-drawn sample and the train/test split), the model session and the latest outputs. Input mutators bump `version`; in live mode a change
 * reruns the model after a short debounce. Datasets kept in this browser (imported CSV files and
 * datasets made with the formula creator) live in IndexedDB (#lib/datasets/store.ts) and are
 * listed after the published ones.
 */
import { loadDataset, loadIndex, loadManifest, modelUrl } from '#lib/data.ts';
import { createdDataset, importedDataset, storedName, storedRef } from '#lib/datasets/spec.ts';
import {
	deleteStored,
	getStored,
	listStored,
	putStored,
	type StoredCreated,
	type StoredDataset,
	type StoredImport
} from '#lib/datasets/store.ts';
import { Engine } from '#lib/engine/engine.ts';
import { buildFeeds, type InputValues } from '#lib/feeds.ts';
import type { RowTarget } from '#lib/rowview.ts';
import { clampTrainSize, lowestTrainSize } from '#lib/split.ts';
import { targetScale, type TargetScale } from '#lib/viz/target.ts';
import type { Selection } from '#lib/renderers/views.ts';
import { cells, logitLens, type Cells } from '#lib/structure.ts';
import type { Dataset, DatasetEntry, Manifest, ModelEntry, Section, Stage, Task, Tensors } from '#lib/types.ts';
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
	/** the input it was run on (the table may have changed since, in manual mode) */
	input: InputValues;
	/** the dataset that input was drawn from */
	dataset: Dataset;
}

/** A line of the collapsed row list: a row, the train/test border, or the collapsed (or expanded) rest of one side */
export type RowLine =
	| { kind: 'row'; row: number }
	| { kind: 'border' }
	| { kind: 'gap'; side: 'train' | 'test'; count: number; expanded: boolean };

/** What the import dialog opens with: a dropped file, or a stored import to edit */
export type ImportRequest = { file?: File; edit?: StoredImport };
/** What the formula creator opens with: nothing (a template), or a created dataset to edit */
export type CreateRequest = { edit?: StoredCreated };

const storedEntry = (record: StoredDataset): DatasetEntry => ({
	name: storedName(record.kind, record.id),
	title: record.spec.title,
	group: record.kind,
	task: record.spec.task ?? 'classification'
});

/** The dataset a stored record gives; throws DatasetError */
const storedDataset = (record: StoredDataset): Dataset =>
	record.kind === 'imported'
		? importedDataset(record.id, record.spec, record.text)
		: createdDataset(record.id, record.spec);

/** The URL parameters naming the model and the task */
const MODEL_PARAM = 'model';
const TASK_PARAM = 'task';
const TASKS: Task[] = ['classification', 'regression'];
const taskOf = (model: ModelEntry): Task => model.task ?? 'classification';

function setUrlParams(params: Record<string, string>) {
	const url = new URL(location.href);
	for (const [key, value] of Object.entries(params)) url.searchParams.set(key, value);
	history.replaceState(history.state, '', url);
}

export class App {
	manifest = $state.raw<Manifest | null>(null);
	models = $state.raw<ModelEntry[]>([]);
	/** what the shown model predicts (the task picker); models and datasets are those of this task */
	task = $state<Task>('classification');
	dataset = $state.raw<Dataset | null>(null);
	datasets = $state.raw<DatasetEntry[]>([]);
	/** the import dialog; null = closed */
	importing = $state.raw<ImportRequest | null>(null);
	/** the formula creator; null = closed */
	creating = $state.raw<CreateRequest | null>(null);
	/** the plot dialog (dataset and decision regions) is open */
	plotting = $state(false);
	/** the guided tour walks through the forward pass: the task, model, dataset, sample and split stay */
	inputLocked = $state(false);
	/** the guided tour hasn't reached the prediction yet: the input table's ŷ stays empty */
	predictionsHidden = $state(false);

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
	/** the layer shown per per-layer section, by section id (0 if unset) */
	layers = $state<Record<string, number>>({});
	/** the head shown per section with per-head stages, by section id (0 if unset) */
	heads = $state<Record<string, number>>({});
	/** the cell (feature group) cell kinds show, for models with cells */
	cell = $state(0);
	/** the readout token token kinds show, or null: the selected cell's token */
	readout = $state<number | null>(null);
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
	/** bumped by every model switch, so a slower earlier one can tell it was overtaken */
	private modelRequest = 0;

	/** The tasks some model predicts, in TASKS order */
	get tasks(): Task[] {
		return TASKS.filter((t) => this.models.some((m) => taskOf(m) === t));
	}

	/** The models of the chosen task */
	get taskModels(): ModelEntry[] {
		return this.models.filter((m) => taskOf(m) === this.task);
	}

	/** The datasets of the chosen task */
	get taskDatasets(): DatasetEntry[] {
		return this.datasets.filter((d) => d.task === this.task);
	}

	get stale() {
		return this.resultVersion !== this.version;
	}

	get rows(): number[][] {
		return this.dataset?.samples[this.sample].rows ?? [];
	}

	get labels(): number[] {
		return this.dataset?.samples[this.sample].labels ?? [];
	}

	/** The loaded model predicts a number per row (its labels are targets) */
	get regression(): boolean {
		return this.manifest?.structure.task === 'regression';
	}

	/** One color scale for the sample's targets (regression; display only) */
	targetScale = $derived.by((): TargetScale => targetScale(this.labels));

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

	layerOf(section: Section | string): number {
		return this.layers[typeof section === 'string' ? section : section.id] ?? 0;
	}

	setLayer(section: Section | string, layer: number) {
		this.layers[typeof section === 'string' ? section : section.id] = layer;
	}

	headOf(section: Section | string | undefined): number {
		return section === undefined ? 0 : (this.heads[typeof section === 'string' ? section : section.id] ?? 0);
	}

	setHead(section: Section | string, head: number) {
		this.heads[typeof section === 'string' ? section : section.id] = head;
	}

	/** The latest run's cells (feature groups), for models with cells */
	get cells(): Cells | null {
		return this.manifest && this.result ? cells(this.manifest.structure, this.result.outputs) : null;
	}

	/** The selected cell, within the latest run's cells */
	get cellIndex(): number {
		const count = this.cells?.count ?? 1;
		return Math.min(this.cell, Math.max(count - 1, 0));
	}

	/** The selected token of token kinds: a readout token, else the selected cell's */
	get token(): number {
		return this.readout ?? (this.cells?.readout ?? 0) + this.cellIndex;
	}

	/** What a section's renderers show: its head, the cell and the token */
	selection(section: Section | string | undefined): Selection {
		return { head: this.headOf(section), cell: this.cellIndex, token: this.token };
	}

	/** Show a cell (and its token) */
	selectCell(cell: number) {
		this.cell = cell;
		this.readout = null;
	}

	/** Show a token: readout tokens first, then the cells' */
	selectToken(token: number) {
		const readout = this.cells?.readout ?? 0;
		if (token < readout) this.readout = token;
		else this.selectCell(token - readout);
	}

	/** Show the cell whose group starts with feature `feature` (a click on a column of the input table);
	 * a dropped feature starts no cell */
	selectFeature(feature: number) {
		const cells = this.cells;
		if (!cells) return;
		for (let c = 0; c < cells.count; c++) {
			if (cells.features(c)[0] === feature) return this.selectCell(c);
		}
	}

	/** The section a row target's layer belongs to (a probe's: the logit lens section) */
	targetSection(target: RowTarget): string | undefined {
		if (target.kind === 'stage') return target.section;
		return this.manifest ? logitLens(this.manifest.structure)?.section.id : undefined;
	}

	/** Pin a row (no toggle) and show how `target` computed it in the row dialog */
	inspect(row: number, target: RowTarget) {
		this.pinned = row;
		this.pinnedFrom = null;
		const section = this.targetSection(target);
		if (target.layer !== null && section) this.setLayer(section, target.layer);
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
		if (limits.max_classes !== undefined && dataset.class_names.length > limits.max_classes) {
			return `The model accepts at most ${limits.max_classes} classes.`;
		}
		if (this.trainSize < 1 || this.trainSize >= this.rows.length) return 'Need at least one train and one test row.';
		return '';
	}

	async init() {
		try {
			const index = await loadIndex();
			this.models = index.models;
			// ?task= picks the task, else ?model='s task, else the first model's; then ?model= if it fits, else the task's first
			const params = new URL(location.href).searchParams;
			const named = index.models.find((m) => m.name === params.get(MODEL_PARAM));
			const wantedTask = TASKS.find((t) => t === params.get(TASK_PARAM));
			this.task = wantedTask && index.models.some((m) => taskOf(m) === wantedTask)
				? wantedTask
				: taskOf(named ?? index.models[0]);
			const model = named && taskOf(named) === this.task ? named : this.taskModels[0];
			const first = index.datasets.find((d) => d.task === this.task) ?? index.datasets[0];
			const [manifest, dataset] = await Promise.all([loadManifest(model.name), loadDataset(first.name)]);
			this.showManifest(manifest);
			this.datasets = [...index.datasets, ...(await this.storedDatasets()).map(storedEntry)];
			this.setDataset(dataset);
			this.engine = new Engine();
			await this.loadSession(manifest, this.modelRequest);
		} catch (err) {
			this.fail(err);
		}
	}

	/** Switch models: the dataset, sample, split and pinned row stay; layers, heads and dialogs reset */
	async selectModel(name: string) {
		if (name === this.manifest?.model || !this.engine || this.inputLocked) return;
		const request = ++this.modelRequest;
		try {
			this.status = 'loading';
			this.progress = { loaded: 0, total: 0 };
			const manifest = await loadManifest(name);
			if (request !== this.modelRequest) return;
			this.showManifest(manifest);
			setUrlParams({ [MODEL_PARAM]: name });
			await this.loadSession(manifest, request);
		} catch (err) {
			if (request === this.modelRequest) this.fail(err);
		}
	}

	/** Switch tasks: the task's first model and first dataset open (the input can't carry over) */
	async selectTask(task: Task) {
		if (task === this.task || !this.engine || this.inputLocked) return;
		const model = this.models.find((m) => taskOf(m) === task);
		const first = this.datasets.find((d) => d.task === task);
		if (!model || !first) return;
		const request = ++this.modelRequest;
		this.task = task;
		try {
			this.status = 'loading';
			this.progress = { loaded: 0, total: 0 };
			const [manifest, dataset] = await Promise.all([loadManifest(model.name), this.loadDatasetEntry(first.name)]);
			if (request !== this.modelRequest) return;
			this.pinned = null;
			this.showManifest(manifest);
			this.setDataset(dataset);
			setUrlParams({ [TASK_PARAM]: task, [MODEL_PARAM]: model.name });
			await this.loadSession(manifest, request);
		} catch (err) {
			if (request === this.modelRequest) this.fail(err);
		}
	}

	/** Show a model's structure; its outputs come with the next run */
	private showManifest(manifest: Manifest) {
		this.manifest = manifest;
		this.result = null;
		this.resultVersion = -1;
		this.engine?.cancelBackground();
		this.layers = {};
		this.heads = {};
		this.cell = 0;
		this.readout = null;
		this.expanded = null;
		this.inspected = null;
		this.pinnedFrom = null;
		this.collapsed = Object.fromEntries(manifest.structure.sections.map((s) => [s.id, SECTION_VIEW[s.role].collapsed]));
	}

	private async loadSession(manifest: Manifest, request: number) {
		await this.engine!.load(modelUrl(manifest.model), manifest, (loaded, total) => {
			if (request === this.modelRequest) this.progress = { loaded, total };
		});
		if (request !== this.modelRequest) return; // another model was picked meanwhile
		this.status = 'ready';
		await this.run();
	}

	setDataset(dataset: Dataset) {
		this.dataset = dataset;
		this.sample = 0;
		this.trainSize = dataset.train_size;
		this.changed();
	}

	async selectDataset(name: string) {
		if (name === this.dataset?.name || this.inputLocked) return;
		try {
			this.setDataset(await this.loadDatasetEntry(name));
		} catch (err) {
			this.fail(err);
		}
	}

	/** A published dataset, or one stored in this browser, by name */
	private async loadDatasetEntry(name: string): Promise<Dataset> {
		const ref = storedRef(name);
		if (ref === null) return loadDataset(name);
		const record = await getStored(ref.id);
		if (!record) throw new Error(`the dataset ${name} is gone`);
		return storedDataset(record);
	}

	/** The datasets stored in this browser; none if its storage is unavailable */
	private async storedDatasets(): Promise<StoredDataset[]> {
		try {
			return await listStored();
		} catch (err) {
			console.warn('datasets stored in this browser are unavailable:', err);
			return [];
		}
	}

	/** The stored record of the dataset shown, if it is one */
	async currentStored(): Promise<StoredDataset | undefined> {
		const ref = this.dataset && storedRef(this.dataset.name);
		return ref ? getStored(ref.id) : undefined;
	}

	/** Store a dataset (new or edited), close its dialog and show it */
	async saveStored(record: StoredDataset) {
		await putStored(record);
		const entry = storedEntry(record);
		const at = this.datasets.findIndex((d) => d.name === entry.name);
		this.datasets = at < 0 ? [...this.datasets, entry] : this.datasets.with(at, entry);
		this.setDataset(storedDataset(record));
		this.importing = null;
		this.creating = null;
	}

	/** Delete a stored dataset; if it is shown, switch to the first dataset */
	async removeStored(id: string) {
		await deleteStored(id);
		const removed = this.datasets.find((d) => storedRef(d.name)?.id === id);
		this.datasets = this.datasets.filter((d) => d !== removed);
		if (removed && this.dataset?.name === removed.name) await this.selectDataset(this.taskDatasets[0].name);
	}

	/** Step to the dataset's next pre-drawn sample */
	resample() {
		if (!this.dataset || this.inputLocked) return;
		this.sample = (this.sample + 1) % this.dataset.samples.length;
		this.changed();
	}

	/** The smallest train size: every class keeps a train row, or two rows for regression (#lib/split.ts) */
	get minTrainSize(): number {
		return lowestTrainSize(this.labels, this.dataset?.task === 'regression');
	}

	/** Move the train/test border; clamped so every class keeps a train row and one test row is left (regression:
	 * two rows on each side) */
	setTrainSize(trainSize: number) {
		const clamped = clampTrainSize(trainSize, this.labels, this.dataset?.task === 'regression');
		if (clamped === this.trainSize || this.inputLocked) return;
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
			if (manifest !== this.manifest) return; // the model was switched meanwhile
			this.result = { ...result, trainSize: input.trainSize, rows: input.features.length, input, dataset };
			this.resultVersion = version;
			this.status = 'ready';
		} catch (err) {
			// a switch releases the session a run may still be using: that run's error is not news
			if (manifest === this.manifest) this.fail(err);
		}
	}

	/**
	 * Run `input` for the outputs `fetches` only, after any main run (the plot's decision regions).
	 * Null when superseded by a newer background run or overtaken by a model switch.
	 */
	async runBackground(input: InputValues, fetches: string[]): Promise<Tensors | null> {
		const { engine, manifest } = this;
		if (!engine || !manifest || this.status === 'loading') return null;
		const result = await engine.runBackground(buildFeeds(manifest, input), fetches);
		return result && manifest === this.manifest ? result.outputs : null;
	}

	/** Drop the waiting background run */
	cancelBackground() {
		this.engine?.cancelBackground();
	}

	private fail(err: unknown) {
		this.status = 'error';
		this.error = err instanceof Error ? err.message : String(err);
	}
}
