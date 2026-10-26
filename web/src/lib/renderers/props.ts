import type { RowLine } from '#lib/state/app.svelte.ts';
import type { Stage, TensorData } from '#lib/types.ts';

/** Where and how a stage is shown; the same for every renderer. */
export interface RenderContext {
	trainSize: number;
	classNames: string[];
	featureNames: string[];
	head: number;
	/** the pinned row (or the first test row) */
	focus: number;
	/** the row under the pointer */
	hover: number | null;
	/** the rows listed in the flow, with gaps and the border; flow columns align to them */
	lines: RowLine[];
	/** pin a row */
	pick: (row: number) => void;
	setHover: (row: number | null) => void;
	/** flow column (false) or enlarged dialog (true) */
	large: boolean;
	/** width factor for flow columns (wider in a breakdown) */
	scale: number;
}

export interface RendererProps {
	tensor: TensorData;
	stage: Stage;
	ctx: RenderContext;
}

export const rowName = (r: number, ctx: RenderContext) => `Row ${r} (${r < ctx.trainSize ? 'train' : 'test'})`;

/** Why train rows show no prediction: their own label is part of the input */
export const TRAIN_ROW_NOTE = 'Train row: its label is part of the input, so the model makes no prediction for it';

/** The pinned row's mark in enlarged views */
export const focusMarks = (ctx: RenderContext) => [{ row: ctx.focus, label: '▸' }];

/** Width of a flow column showing `cols` values per row: narrow matrices get room per value. */
export const stripWidth = (cols: number, ctx: RenderContext) => (cols <= 1 ? 10 : cols <= 6 ? cols * 8 : 40) * ctx.scale;

/** Heatmap size in the enlarged dialog: room for every row and column. */
export function heatmapSize(rows: number, cols: number) {
	return { width: Math.min(880, Math.max(240, cols * 8)), height: Math.min(560, Math.max(240, rows * 8)) };
}

/** Props RowStrips takes from the context */
export const stripProps = (ctx: RenderContext) => ({
	lines: ctx.lines,
	focus: ctx.focus,
	hover: ctx.hover,
	onpick: ctx.pick,
	onhover: ctx.setHover
});
