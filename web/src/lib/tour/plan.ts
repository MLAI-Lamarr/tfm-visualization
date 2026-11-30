/**
 * The guided tour's steps and timing, as pure functions (the Tour class in tour.svelte.ts runs them).
 *
 * Steps: the task, the model and the dataset (setup: the real header controls), the input table, one step per
 * structure section, a wrap-up. Entering a section step reveals its flow columns one after the other (a
 * cascade), each one row after the other: the first two rows fill left to right, one dimension after another,
 * slowly enough to follow (SLOW_ROW_MS each), then the remaining rows quickly (FAST_ROWS_MS for all of them).
 * A queries × keys matrix fills its own rows (queries) that way, key by key. A per-layer section cascades its
 * first layer, then flips through the others quickly, every column refilling row by row in the same pattern,
 * squeezed into FLIP_MS, while the logit lens column fills one layer at a time.
 *
 * Reveal values are display only: the run computed everything; the tour hides and uncovers it.
 */
import { flowColumns } from '#lib/flow.ts';
import { lensShare } from '#lib/lens.ts';
import { layerCount } from '#lib/structure.ts';
import type { Kind, Section, Structure } from '#lib/types.ts';
import { SECTION_VIEW } from '#lib/view.ts';

export type TourStep =
	| { kind: 'task' }
	| { kind: 'model' }
	| { kind: 'dataset' }
	| { kind: 'input' }
	| { kind: 'section'; section: Section; index: number }
	| { kind: 'wrapup' };

/** the setup steps come first; the forward pass (input, sections, wrap-up) needs a fresh result */
export const SETUP_STEPS = 3;

export function tourSteps(structure: Structure | null): TourStep[] {
	const sections = structure?.sections ?? [];
	return [
		{ kind: 'task' },
		{ kind: 'model' },
		{ kind: 'dataset' },
		{ kind: 'input' },
		...sections.map((section, index) => ({ kind: 'section' as const, section, index })),
		{ kind: 'wrapup' }
	];
}

/** ms (at 1×) each of the first rows of a column takes to fill, how many rows go at that pace, and the ms all
 * the other rows take together */
export const SLOW_ROW_MS = 600;
export const SLOW_ROWS = 2;
export const FAST_ROWS_MS = 700;
/** ms (at 1×) a column takes to fill, and a layer flip */
export const COLUMN_MS = SLOW_ROWS * SLOW_ROW_MS + FAST_ROWS_MS;
export const FLIP_MS = 400;
/** ms (real time) Play waits on a step after its animation ended, to read the text */
export const READ_MS = 3500;
export const SPEEDS = [1, 2, 4] as const;

/** slow at first, then faster: the share of a column revealed after the share t of its time */
export const ease = (t: number) => {
	const c = Math.min(1, Math.max(0, t));
	return c * c;
};

/** the id of the logit lens column (LogitLensColumn's data-col) */
export const LENS_COLUMN = 'logit-lens';

/** kinds whose flow column is a queries × keys matrix: filling it left to right goes key by key */
export const KEY_MATRIX = new Set<Kind>(['attention_scores', 'attention_probs', 'induced_attention']);

export interface PlanColumn {
	id: string;
	/** a queries × keys matrix: it fills key by key, the key row is highlighted */
	keys: boolean;
	/** an attention the tour draws computing (cell by cell, with arrows from where its inputs are): the scores
	 * from the Q · K · V column, the probabilities from the scores matrix (`from`: that column's id) */
	computes?: { kind: 'attention_scores' | 'attention_probs'; from: string };
}

export interface SectionPlan {
	section: Section;
	/** the section's flow columns, left to right, without the logit lens column of the lens' own section */
	columns: PlanColumn[];
	/** layers flipped through after the first (0 if not per layer) */
	flips: number;
	/** the logit lens is about this section's layers (it fills during the flips) */
	lensLayers: number | null;
}

/** What entering a section reveals */
export function sectionPlan(structure: Structure, section: Section): SectionPlan {
	const lensSection = structure.logit_lens?.section;
	const lensHere = SECTION_VIEW[section.role].logitLens && lensSection !== section.id;
	const columns: PlanColumn[] = flowColumns(section.stages).map((c) => {
		const column: PlanColumn = { id: c.id, keys: c.kind === 'stage' && KEY_MATRIX.has(c.stage.kind) };
		if (c.kind !== 'stage') return column;
		const kind = c.stage.kind;
		if (kind === 'attention_scores') column.computes = { kind, from: `qkv-${c.stage.id}` };
		if (kind === 'attention_probs' && c.stage.inputs?.scores) column.computes = { kind, from: c.stage.inputs.scores };
		return column;
	});
	if (lensHere && structure.logit_lens) columns.push({ id: LENS_COLUMN, keys: false });
	const layers = layerCount(section);
	return {
		section,
		columns,
		flips: Math.max(0, layers - 1),
		lensLayers: lensSection === section.id ? layers : null
	};
}

/** ms (at 1×) the plan's animation takes */
export const planDuration = (plan: SectionPlan) => plan.columns.length * COLUMN_MS + plan.flips * FLIP_MS;

/** the layer shown `elapsed` ms into the plan (0 during the cascade, then one per flip) */
export function planLayer(plan: SectionPlan, elapsed: number): number {
	const flipTime = elapsed - plan.columns.length * COLUMN_MS;
	if (flipTime <= 0 || plan.flips === 0) return 0;
	return Math.min(plan.flips, Math.floor(flipTime / FLIP_MS) + 1);
}

/**
 * What a flow column shows: nothing, everything, a share of its width over every row (a layer flip, the logit
 * lens), or its rows one after the other, `t` ms (at 1×) into its fill (rowProgress says which row).
 */
export type Reveal =
	| { kind: 'hidden' }
	| { kind: 'done' }
	| { kind: 'width'; share: number }
	| { kind: 'rows'; t: number };

export const HIDDEN: Reveal = { kind: 'hidden' };
export const DONE: Reveal = { kind: 'done' };
export const width = (share: number): Reveal => (share >= 1 ? DONE : share <= 0 ? HIDDEN : { kind: 'width', share });

/** What column `index` of the plan shows after `elapsed` ms; `start` = the share of its width shown before
 * (the logit lens column: it then fills the rest of its width over every row) */
export function columnReveal(plan: SectionPlan, index: number, elapsed: number, start = 0): Reveal {
	const cascadeEnd = plan.columns.length * COLUMN_MS;
	if (elapsed < cascadeEnd || plan.flips === 0) {
		const t = elapsed - index * COLUMN_MS;
		if (t >= COLUMN_MS) return DONE;
		if (start > 0) return width(start + (1 - start) * ease(t / COLUMN_MS));
		return t <= 0 ? HIDDEN : { kind: 'rows', t };
	}
	// a flip: every column refills row by row, the whole fill squeezed into FLIP_MS
	const flipTime = elapsed - cascadeEnd;
	if (flipTime >= plan.flips * FLIP_MS) return DONE;
	return { kind: 'rows', t: ((flipTime % FLIP_MS) / FLIP_MS) * COLUMN_MS };
}

/**
 * The row of `rows` a column filling row by row has reached `t` ms (at 1×) into its fill, and the share of that
 * row's width shown. Rows go in order; the SLOW_ROWS rows from `slowFrom` on take SLOW_ROW_MS each, all the
 * others share FAST_ROWS_MS (a matrix starts slow at the first row the flow lists: rows hidden in a collapsed gap
 * before it go fast). A column with only slow rows spreads them over the whole COLUMN_MS. `slow`: the row goes at
 * the readable pace.
 */
export function rowProgress(t: number, rows: number, slowFrom = 0): { row: number; share: number; slow: boolean } {
	if (rows <= 0 || t >= COLUMN_MS) return { row: rows, share: 0, slow: false };
	const from = Math.min(Math.max(0, slowFrom), rows - 1);
	const slowRows = Math.min(SLOW_ROWS, rows - from);
	const fast = rows - slowRows;
	const slowMs = fast > 0 ? SLOW_ROW_MS : COLUMN_MS / slowRows;
	const fastMs = fast > 0 ? FAST_ROWS_MS / fast : 0;
	let c = Math.max(0, t);
	// the fast rows before the slow ones, the slow ones, the fast rest
	const before = from * fastMs;
	if (c < before) return partial(c / fastMs, 0, false);
	c -= before;
	if (c < slowRows * slowMs) return partial(c / slowMs, from, true);
	c -= slowRows * slowMs;
	const row = Math.min(rows - 1, from + slowRows + Math.floor(c / fastMs));
	return { row, share: Math.min(1, c / fastMs - (row - from - slowRows)), slow: false };
}

const partial = (u: number, first: number, slow: boolean) => ({
	row: first + Math.floor(u),
	share: u - Math.floor(u),
	slow
});

/** The row whose key column the filling queries × keys matrix has reached: rows × share, while it's a train row */
export function keyRow(share: number, rows: number, trainSize: number): number | null {
	if (share <= 0 || share >= 1) return null;
	const row = Math.floor(share * rows);
	return row < trainSize ? row : null;
}

/**
 * The logit lens column's reveal while a plan with lensLayers runs: the first layer's decoder once the cascade
 * ends, then one more per flip (L1 … Ln of n layers + Out: the final decoder stays for the prediction section).
 */
export function lensReveal(plan: SectionPlan, elapsed: number): number {
	const layers = plan.lensLayers ?? 0;
	if (layers === 0) return 0;
	const decoders = layers + 1;
	const cascadeEnd = plan.columns.length * COLUMN_MS;
	if (elapsed < cascadeEnd) return 0;
	if (plan.flips === 0) return lensShare(0, decoders);
	const flipTime = elapsed - cascadeEnd;
	const layer = Math.min(plan.flips, flipTime / FLIP_MS);
	const done = Math.floor(layer);
	const from = lensShare(done, decoders);
	const to = lensShare(Math.min(done + 1, layers - 1), decoders);
	return from + (to - from) * ease(layer - done);
}

/** The lens column's reveal once its section's plan has run */
export const lensDone = (layers: number) => lensShare(layers - 1, layers + 1);
