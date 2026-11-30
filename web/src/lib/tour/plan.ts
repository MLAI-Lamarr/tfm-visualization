/**
 * The guided tour's steps and timing, as pure functions (the Tour class in tour.svelte.ts runs them).
 *
 * Steps: the task, the model and the dataset (setup: the real header controls), the input table, one step per
 * structure section, a wrap-up. Entering a section step reveals its flow columns left to right: each column's
 * strips fill one dimension after another, slowly at first and then faster (EASE), one column after the
 * other (a cascade). A per-layer section cascades its first layer, then flips through the others quickly,
 * every column refilling per flip, while the logit lens column fills one layer at a time.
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

/** ms (at 1×) a column takes to fill, and a layer flip */
export const COLUMN_MS = 1500;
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

export interface SectionPlan {
	section: Section;
	/** the section's flow columns, left to right, without the logit lens column of the lens' own section */
	columns: { id: string; keys: boolean }[];
	/** layers flipped through after the first (0 if not per layer) */
	flips: number;
	/** the logit lens is about this section's layers (it fills during the flips) */
	lensLayers: number | null;
}

/** What entering a section reveals */
export function sectionPlan(structure: Structure, section: Section): SectionPlan {
	const lensSection = structure.logit_lens?.section;
	const lensHere = SECTION_VIEW[section.role].logitLens && lensSection !== section.id;
	const columns = flowColumns(section.stages).map((c) => ({
		id: c.id,
		keys: c.kind === 'stage' && KEY_MATRIX.has(c.stage.kind)
	}));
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

/** How much of column `index` of the plan is revealed after `elapsed` ms, from `start` (what was revealed before) */
export function columnReveal(plan: SectionPlan, index: number, elapsed: number, start = 0): number {
	const cascadeEnd = plan.columns.length * COLUMN_MS;
	if (elapsed < cascadeEnd || plan.flips === 0) {
		const share = ease((elapsed - index * COLUMN_MS) / COLUMN_MS);
		return start + (1 - start) * share;
	}
	// a flip: every column refills from empty
	const flipTime = elapsed - cascadeEnd;
	if (flipTime >= plan.flips * FLIP_MS) return 1;
	return ease((flipTime % FLIP_MS) / FLIP_MS);
}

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
