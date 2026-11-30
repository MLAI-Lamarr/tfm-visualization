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
	COLUMN_MS,
	keyRow,
	LENS_COLUMN,
	lensDone,
	lensReveal,
	planDuration,
	planLayer,
	READ_MS,
	sectionPlan,
	SETUP_STEPS,
	SPEEDS,
	tourSteps,
	type SectionPlan,
	type TourStep
} from './plan.ts';

export interface Rect {
	left: number;
	top: number;
	width: number;
	height: number;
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
			this.plan = sectionPlan(structure, step.section);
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

	/** How much of a flow column is revealed now (1 = all; the tour off reveals everything) */
	reveal(sectionIndex: number, column: string): number {
		if (!this.active) return 1;
		const step = this.step;
		if (step.kind === 'wrapup') return 1;
		if (step.kind !== 'section') return 0;
		const structure = this.app.manifest!.structure;
		const lensIndex = structure.sections.findIndex((s) => s.id === structure.logit_lens?.section);
		const lensLayers = lensIndex >= 0 ? (structure.sections[lensIndex].layers?.count ?? 0) : 0;
		const lensBefore = lensIndex >= 0 && lensIndex < step.index;
		if (sectionIndex < step.index) return 1;
		if (sectionIndex > step.index) {
			if (column !== LENS_COLUMN) return 0;
			if (lensBefore) return lensDone(lensLayers);
			return lensIndex === step.index && this.plan ? lensReveal(this.plan, this.elapsed) : 0;
		}
		const plan = this.plan;
		const i = plan?.columns.findIndex((c) => c.id === column) ?? -1;
		if (!plan || i < 0) return 1;
		const start = column === LENS_COLUMN && lensBefore ? lensDone(lensLayers) : 0;
		return columnReveal(plan, i, this.elapsed, start);
	}

	/** Apply the reveal to every flow column, and hover the row whose key the filling matrix has reached */
	private sync() {
		const sections = this.app.manifest?.structure.sections ?? [];
		for (const el of document.querySelectorAll<HTMLElement>('[data-section]')) {
			const index = sections.findIndex((s) => s.id === el.dataset.section);
			for (const col of el.querySelectorAll<HTMLElement>('[data-col]')) {
				const value = index < 0 ? 1 : this.reveal(index, col.dataset.col!);
				if (value >= 1) {
					if (col.hasAttribute('data-reveal')) {
						col.removeAttribute('data-reveal');
						col.style.removeProperty('--reveal');
					}
				} else {
					col.setAttribute('data-reveal', value <= 0 ? '0' : '');
					col.style.setProperty('--reveal', value.toFixed(4));
				}
			}
		}
		this.hoverKey();
	}

	/** While a queries × keys matrix fills, the row of the key column it has reached is highlighted */
	private hoverKey() {
		const plan = this.plan;
		const result = this.app.result;
		if (!plan || !result || !this.animating) return;
		const i = Math.floor(this.elapsed / COLUMN_MS);
		const column = plan.columns[i];
		if (!column?.keys) return this.clearHover();
		const col = document.querySelector<HTMLElement>(
			`[data-section="${plan.section.id}"] [data-col="${column.id}"]`
		);
		const body = col && [...col.children].find((c) => !c.classList.contains('title'));
		const canvas = col?.querySelector('canvas');
		if (!body || !canvas) return;
		// the clip reveals the column's body left to right; where is that edge on the matrix?
		const box = body.getBoundingClientRect();
		const matrix = canvas.getBoundingClientRect();
		const edge = box.left + box.width * columnReveal(plan, i, this.elapsed);
		const row = keyRow((edge - matrix.left) / matrix.width, result.rows, result.trainSize);
		if (row === null) return this.clearHover();
		if (this.app.hover !== row) this.app.hover = row;
		this.hovered = row;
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
