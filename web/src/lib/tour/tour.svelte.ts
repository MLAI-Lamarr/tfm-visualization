/**
 * The guided tour (components/TourOverlay.svelte draws it): steps through the setup (task, model, dataset: the
 * real header controls), the input table, every section of the forward pass and a wrap-up, spotlighting each on
 * the real flow. Section steps reveal their columns as plan.ts says. The reveal is applied to the DOM every
 * frame (an attribute and a CSS variable per flow column, styled in app.css), so it survives Svelte re-creating
 * a column. From the input step on, the input is locked (App.inputLocked); the tour pins the first test row if
 * none is pinned, expands collapsed sections on visit and restores them on exit.
 */
import type { App } from '#lib/state/app.svelte.ts';
import type { Manifest } from '#lib/types.ts';
import {
	columnReveal,
	columnAt,
	DONE,
	HIDDEN,
	keyRow,
	LENS_COLUMN,
	lensDone,
	lensReveal,
	MATRIX_ROW_MS,
	planDuration,
	planLayer,
	READ_MS,
	rowProgress,
	sectionPlan,
	SETUP_STEPS,
	SPEEDS,
	tourSteps,
	width,
	type PlanColumn,
	type Reveal,
	type SectionPlan,
	type TourStep
} from './plan.ts';

export interface Rect {
	left: number;
	top: number;
	width: number;
	height: number;
}

/**
 * An attention being computed, cell by cell (TourOverlay draws it in viewport coordinates): the cell, arrows into
 * it (scores: from row q's Q sub-strip along matrix row q, and from row k's K sub-strip down matrix column k;
 * probabilities: from the scores matrix's row q, a softmax over that whole row), and that row of the scores.
 */
export interface Computing {
	cell: Rect;
	arrows: { d: string; tone: 'query' | 'key' | 'softmax' }[];
	/** the scores row a probability is computed from */
	source?: Rect;
}

/** the element a step spotlights */
export function targetSelector(step: TourStep): string {
	switch (step.kind) {
		case 'section':
			return `[data-section="${step.section.id}"]`;
		case 'wrapup':
			return 'main';
		default:
			return `[data-tour="${step.kind}"]`;
	}
}

/** the first row the flow lists (rows before it are hidden in the collapsed train gap) */
const firstListedRow = () => Number(document.querySelector<HTMLElement>('[data-band-row]')?.dataset.bandRow ?? 0);

const reducedMotion = () =>
	typeof matchMedia === 'function' && matchMedia('(prefers-reduced-motion: reduce)').matches;

export class Tour {
	active = $state(false);
	index = $state(0);
	playing = $state(false);
	speed = $state<(typeof SPEEDS)[number]>(1);
	/** the current section step's animation is running */
	animating = $state(false);
	/** the spotlighted element's box in the viewport */
	rect = $state.raw<Rect | null>(null);
	/** the attention cell being computed, with its arrows */
	computing = $state.raw<Computing | null>(null);

	/** ms (scaled by the speed) into the current section step */
	private elapsed = 0;
	private plan: SectionPlan | null = null;
	private last = 0;
	private frame = 0;
	/** when Play moves on (performance.now()), once the step's animation ended */
	private readUntil = 0;
	/** the row the tour set as hovered (a key being filled), to clear only its own */
	private hovered: number | null = null;
	private saved: { manifest: Manifest | null; collapsed: Record<string, boolean> } | null = null;

	constructor(private app: App) {}

	steps = $derived.by(() => tourSteps(this.app.manifest?.structure ?? null));

	get step(): TourStep {
		return this.steps[Math.min(this.index, this.steps.length - 1)];
	}

	/** the forward pass can start: a result of the current input */
	get ready(): boolean {
		const app = this.app;
		return app.result !== null && !app.stale && app.status === 'ready';
	}

	get canNext(): boolean {
		if (this.index >= this.steps.length - 1) return false;
		return this.index + 1 < SETUP_STEPS || this.ready;
	}

	start() {
		if (this.active) return;
		this.saved = { manifest: this.app.manifest, collapsed: { ...this.app.collapsed } };
		this.active = true;
		this.playing = false;
		this.last = performance.now();
		this.goto(0);
		this.frame = requestAnimationFrame(this.tick);
	}

	exit() {
		if (!this.active) return;
		cancelAnimationFrame(this.frame);
		this.active = false;
		this.playing = false;
		this.animating = false;
		this.plan = null;
		this.clearHover();
		const app = this.app;
		app.inputLocked = false;
		app.predictionsHidden = false;
		if (this.saved && this.saved.manifest === app.manifest) app.collapsed = this.saved.collapsed;
		this.saved = null;
		this.sync();
		this.compute();
		this.rect = null;
	}

	next() {
		if (this.canNext) this.goto(this.index + 1);
		else if (this.index === this.steps.length - 1) this.exit();
	}

	back() {
		if (this.index > 0) this.goto(this.index - 1);
	}

	togglePlay() {
		this.playing = !this.playing;
		this.readUntil = performance.now() + (this.animating ? 0 : READ_MS);
	}

	/** finish the current step's animation */
	skip() {
		if (this.plan) this.elapsed = planDuration(this.plan);
	}

	setSpeed(speed: (typeof SPEEDS)[number]) {
		this.speed = speed;
	}

	goto(index: number) {
		const app = this.app;
		this.index = Math.max(0, Math.min(index, this.steps.length - 1));
		const step = this.step;
		this.clearHover();
		app.inputLocked = this.index >= SETUP_STEPS;
		app.predictionsHidden = !(step.kind === 'wrapup' || (step.kind === 'section' && step.section.role === 'prediction'));
		this.readUntil = performance.now() + READ_MS;
		this.plan = null;
		this.animating = false;
		if (this.index >= SETUP_STEPS && app.pinned === null && app.result) app.pick(app.result.trainSize);
		if (step.kind === 'section') {
			const structure = app.manifest!.structure;
			this.plan = sectionPlan(structure, step.section, app.result?.rows ?? 0);
			this.elapsed = reducedMotion() ? planDuration(this.plan) : 0;
			this.animating = this.elapsed < planDuration(this.plan);
			app.collapsed[step.section.id] = false;
			if (step.section.per_layer) app.setLayer(step.section, planLayer(this.plan, this.elapsed));
		}
		this.scrollToStep();
	}

	/** bring the step's element into view once it is drawn */
	private scrollToStep() {
		requestAnimationFrame(() => {
			const el = document.querySelector(targetSelector(this.step));
			if (!el) return;
			const wide = el.getBoundingClientRect().width > innerWidth * 0.6;
			el.scrollIntoView({ block: 'nearest', inline: wide ? 'start' : 'center', behavior: reducedMotion() ? 'auto' : 'smooth' });
		});
	}

	private tick = (now: number) => {
		if (!this.active) return;
		const dt = Math.min(now - this.last, 100); // a background tab stops frames: don't jump
		this.last = now;
		this.advance(dt);
		this.sync();
		this.compute();
		this.measure();
		if (this.playing && !this.animating && now >= this.readUntil && this.canNext) this.next();
		this.frame = requestAnimationFrame(this.tick);
	};

	private advance(dt: number) {
		const plan = this.plan;
		if (!plan) return;
		const total = planDuration(plan);
		const wasAnimating = this.animating;
		this.elapsed = Math.min(total, this.elapsed + dt * this.speed);
		this.animating = this.elapsed < total;
		if (wasAnimating && !this.animating) {
			this.readUntil = performance.now() + READ_MS;
			this.clearHover();
		}
		const section = plan.section;
		if (plan.flips > 0) {
			const layer = planLayer(plan, this.elapsed);
			if (this.app.layerOf(section) !== layer) this.app.setLayer(section, layer);
		}
	}

	/** What a flow column shows now (everything when the tour is off) */
	reveal(sectionIndex: number, column: string): Reveal {
		if (!this.active) return DONE;
		const step = this.step;
		if (step.kind === 'wrapup') return DONE;
		if (step.kind !== 'section') return HIDDEN;
		const structure = this.app.manifest!.structure;
		const lensIndex = structure.sections.findIndex((s) => s.id === structure.logit_lens?.section);
		const lensLayers = lensIndex >= 0 ? (structure.sections[lensIndex].layers?.count ?? 0) : 0;
		const lensBefore = lensIndex >= 0 && lensIndex < step.index;
		if (sectionIndex < step.index) return DONE;
		if (sectionIndex > step.index) {
			if (column !== LENS_COLUMN) return HIDDEN;
			if (lensBefore) return width(lensDone(lensLayers));
			return lensIndex === step.index && this.plan ? width(lensReveal(this.plan, this.elapsed)) : HIDDEN;
		}
		const plan = this.plan;
		const i = plan?.columns.findIndex((c) => c.id === column) ?? -1;
		if (!plan || i < 0) return DONE;
		const start = column === LENS_COLUMN && lensBefore ? lensDone(lensLayers) : 0;
		return columnReveal(plan, i, this.elapsed, start);
	}

	/**
	 * Apply the reveal to every flow column: a hidden one hides its body (app.css), a partly shown one gets a clip
	 * polygon in its own coordinates. Row by row, the rows are the flow's row bands (a collapsed gap and the
	 * train/test border are shown with the row below them, a gap at the end with the column's end), or a
	 * queries × keys matrix's own rows (its canvas).
	 */
	private sync() {
		const sections = this.app.manifest?.structure.sections ?? [];
		let bands: DOMRect[] | null = null; // measured once per frame, when a column needs them
		const bandRects = () =>
			(bands ??= [...document.querySelectorAll<HTMLElement>('[data-band-row]')].map((b) =>
				b.getBoundingClientRect()
			));
		for (const el of document.querySelectorAll<HTMLElement>('[data-section]')) {
			const index = sections.findIndex((s) => s.id === el.dataset.section);
			for (const col of el.querySelectorAll<HTMLElement>('[data-col]')) {
				const reveal = index < 0 ? DONE : this.reveal(index, col.dataset.col!);
				const clip = reveal.kind === 'hidden' || reveal.kind === 'done' ? null : this.clipPath(col, reveal, bandRects);
				if (reveal.kind === 'done' || (reveal.kind !== 'hidden' && clip === null)) {
					if (col.hasAttribute('data-reveal')) {
						col.removeAttribute('data-reveal');
						col.style.removeProperty('clip-path');
					}
				} else if (reveal.kind === 'hidden') {
					col.setAttribute('data-reveal', '0');
					col.style.removeProperty('clip-path');
				} else {
					col.setAttribute('data-reveal', '');
					col.style.setProperty('clip-path', clip!);
				}
			}
		}
		this.hoverKey();
	}

	/** The clip polygon of a partly shown column (null: nothing left to hide) */
	private clipPath(col: HTMLElement, reveal: Reveal, bandRects: () => DOMRect[]): string | null {
		const box = col.getBoundingClientRect();
		const w = box.width;
		const far = 4000; // past every edge: overflowing arrows stay visible where the rows are shown
		const polygon = (top: number, bottom: number, x: number) => {
			const [t, b] = [top - box.top, bottom - box.top];
			return `polygon(${-far}px ${-far}px, ${w + far}px ${-far}px, ${w + far}px ${t}px, ${x}px ${t}px, ${x}px ${b}px, ${-far}px ${b}px)`;
		};
		const units = bandRects();
		if (reveal.kind === 'width') {
			const firstLine = document.querySelector('[data-band-row], [data-band-gap]')?.getBoundingClientRect();
			return polygon(firstLine?.top ?? box.top, box.bottom + far, reveal.share * w);
		}
		if (reveal.kind !== 'rows') return null;
		const matrix = this.isKeyMatrix(col) ? col.querySelector('canvas')?.getBoundingClientRect() : undefined;
		if (matrix && this.app.result) {
			const rows = this.app.result.rows;
			const { row, share } = rowProgress(reveal.t, rows, firstListedRow(), MATRIX_ROW_MS);
			if (row >= rows) return null;
			const h = matrix.height / rows;
			return polygon(matrix.top + row * h, matrix.top + (row + 1) * h, matrix.left - box.left + share * matrix.width);
		}
		const { row, share } = rowProgress(reveal.t, units.length);
		if (row >= units.length) return null;
		return polygon(units[row].top, units[row].bottom, share * w);
	}

	private isKeyMatrix(col: HTMLElement): boolean {
		return !!this.plan?.columns.find((c) => c.id === col.dataset.col)?.keys;
	}

	/** While the first rows (queries) of a queries × keys matrix fill, the row of the key they have reached is highlighted */
	private hoverKey() {
		const plan = this.plan;
		const result = this.app.result;
		if (!plan || !result || !this.animating) return;
		const i = columnAt(plan, this.elapsed);
		const column = plan.columns[i];
		const reveal = column?.keys ? columnReveal(plan, i, this.elapsed) : null;
		if (reveal?.kind !== 'rows') return this.clearHover();
		const { share, slow } = rowProgress(reveal.t, result.rows, firstListedRow(), MATRIX_ROW_MS);
		const row = slow ? keyRow(share, result.rows, result.trainSize) : null;
		if (row === null) return this.clearHover();
		if (this.app.hover !== row) this.app.hover = row;
		this.hovered = row;
	}

	/**
	 * While an attention's column fills during the cascade, the cell being computed and arrows from its inputs;
	 * the column's own arrows and ribbons (which point at the pinned row) are hidden meanwhile (data-computing,
	 * app.css). Key arrows only while the first, slow rows fill: later rows go by too fast to follow a key.
	 */
	private compute() {
		const found = this.computingColumn();
		for (const el of document.querySelectorAll<HTMLElement>('[data-computing]')) {
			if (el !== found?.col) el.removeAttribute('data-computing');
		}
		if (!found) return void (this.computing && (this.computing = null));
		const { col, column, t } = found;
		col.setAttribute('data-computing', '');
		const result = this.app.result!;
		const m = col.querySelector('canvas')?.getBoundingClientRect();
		if (!m) return;
		const n = result.rows;
		const { row: q, share, slow } = rowProgress(t, n, firstListedRow(), MATRIX_ROW_MS);
		const k = Math.min(n - 1, Math.floor(share * n));
		const [cw, ch] = [m.width / n, m.height / n];
		const cell = { left: m.left + k * cw, top: m.top + q * ch, width: cw, height: ch };
		const [cx, cy] = [cell.left + cw / 2, cell.top + ch / 2];
		/** along matrix row q from the left, into the cell */
		const intoRow = (x: number, y: number) =>
			`M ${x} ${y} C ${x + 40} ${y}, ${m.left - 40} ${cy}, ${m.left - 2} ${cy} L ${cell.left} ${cy}`;
		const section = this.plan!.section.id;
		const source = document.querySelector(`[data-section="${section}"] [data-col="${column.computes!.from}"]`);
		if (!source) return;
		if (column.computes!.kind === 'attention_scores') {
			const x = source.getBoundingClientRect().right + 2;
			const arrows: Computing['arrows'] = [{ d: intoRow(x, this.lineY(q, 1 / 6)), tone: 'query' }];
			if (slow) {
				// from row k's K sub-strip, over the matrix, down column k into the cell
				const [y, top] = [this.lineY(k, 1 / 2), m.top - 10];
				arrows.push({ d: `M ${x} ${y} C ${x + 60} ${y}, ${cx} ${top - 60}, ${cx} ${top} L ${cx} ${cell.top}`, tone: 'key' });
			}
			this.computing = { cell, arrows };
		} else {
			const s = source.querySelector('canvas')?.getBoundingClientRect();
			if (!s) return;
			const sh = s.height / n;
			const sourceRow = { left: s.left, top: s.top + q * sh, width: s.width, height: sh };
			this.computing = { cell, arrows: [{ d: intoRow(s.right + 2, sourceRow.top + sh / 2), tone: 'softmax' }], source: sourceRow };
		}
	}

	/** The attention column filling its rows during the cascade, if any */
	private computingColumn(): { col: HTMLElement; column: PlanColumn; t: number } | null {
		const plan = this.plan;
		if (!this.active || !plan || !this.animating || !this.app.result) return null;
		const i = columnAt(plan, this.elapsed);
		const column = plan.columns[i];
		if (!column?.computes || i >= plan.columns.length) return null;
		const reveal = columnReveal(plan, i, this.elapsed);
		if (reveal.kind !== 'rows') return null;
		const col = document.querySelector<HTMLElement>(`[data-section="${plan.section.id}"] [data-col="${column.id}"]`);
		return col ? { col, column, t: reveal.t } : null;
	}

	/** y (viewport) at `at` of row r's line, or the middle of the collapsed gap hiding it */
	private lineY(row: number, at: number): number {
		const band = document.querySelector(`[data-band-row="${row}"]`);
		if (band) {
			const r = band.getBoundingClientRect();
			return r.top + r.height * at;
		}
		const side = row < (this.app.result?.trainSize ?? 0) ? 'train' : 'test';
		const gap = document.querySelector(`[data-band-gap="${side}"]`)?.getBoundingClientRect();
		return gap ? gap.top + gap.height / 2 : 0;
	}

	private clearHover() {
		if (this.hovered !== null && this.app.hover === this.hovered) this.app.hover = null;
		this.hovered = null;
	}

	private measure() {
		const el = document.querySelector(targetSelector(this.step));
		if (!el) return void (this.rect && (this.rect = null));
		const r = el.getBoundingClientRect();
		const old = this.rect;
		if (old && old.left === r.left && old.top === r.top && old.width === r.width && old.height === r.height) return;
		this.rect = { left: r.left, top: r.top, width: r.width, height: r.height };
	}
}
