import type { RowLine } from '#lib/state/app.svelte.ts';
import type { Kind, Stage, TensorData } from '#lib/types.ts';
import type { TargetScale } from '#lib/viz/target.ts';
import { nr } from '#lib/numbering.ts';

/** Where and how a stage is shown; the same for every renderer. */
export interface RenderContext {
	trainSize: number;
	classNames: string[];
	featureNames: string[];
	head: number;
	/** the cell (feature group) cell kinds show */
	cell: number;
	/** the token token kinds show: readout tokens first, then one per cell */
	token: number;
	/** the shape kind of a stage's output (a residual add has its x's) */
	kindOf: (stage: Stage) => Kind;
	/** "Cell 2 · sepal width, …"; "CLS 1" or a cell's name */
	cellName: (cell: number) => string;
	tokenName: (token: number) => string;
	/** readout tokens before the cells in token kinds, and the run's valid cells (0 and 1 without cells) */
	readout: number;
	cellCount: number;
	/** select a cell (and its token), or a token (a readout token keeps the cell) */
	selectCell: (cell: number) => void;
	selectToken: (token: number) => void;
	/** the pinned row (or the first test row) */
	focus: number;
	/** the row under the pointer */
	hover: number | null;
	/** the rows listed in the flow, with gaps and the border; flow columns align to them */
	lines: RowLine[];
	/** pin a row, in the view of stage `from` if given */
	pick: (row: number, from?: Stage) => void;
	/** the stage whose view the pinned row was clicked in */
	pinnedFrom: Stage | null;
	setHover: (row: number | null) => void;
	/** pin a row and open the row dialog for `stage` (flow columns only); else a click pins the row */
	inspect?: (row: number, stage: Stage) => void;
	/** the rows' labels: class indices, or the targets of a regression sample */
	labels: number[];
	/** regression: one color scale for targets and predictions */
	target: TargetScale;
	/** the regression decoder whose quantiles a stage outputs: its ŷ and 10% / 90% quantiles per row */
	summary: (stage: Stage) => { pred: TensorData; lower: TensorData; upper: TensorData } | undefined;
	/** flow column (false) or enlarged dialog (true) */
	large: boolean;
	/** width factor: flow columns (wider in a breakdown), or the enlarged heatmap's maximum width */
	scale: number;
}

export interface RendererProps {
	tensor: TensorData;
	stage: Stage;
	ctx: RenderContext;
}

export const rowName = (r: number, ctx: RenderContext) => `Row ${nr(r)} (${r < ctx.trainSize ? 'train' : 'test'})`;

/** Why train rows show no prediction: their own label is part of the input */
export const TRAIN_ROW_NOTE = 'Train row: its label is part of the input, so the model makes no prediction for it';

/** The pinned row's mark in enlarged views */
export const focusMarks = (ctx: RenderContext) => [{ row: ctx.focus, label: '▸' }];

/** Width of a flow column showing `cols` values per row: narrow matrices get room per value. */
export const stripWidth = (cols: number, ctx: RenderContext) => (cols <= 1 ? 10 : cols <= 6 ? cols * 8 : 40) * ctx.scale;

/** Heatmap size in the enlarged dialog: room for every row and column, up to 880 px · scale wide. */
export function heatmapSize(rows: number, cols: number, scale = 1) {
	const maxWidth = 880 * scale;
	return {
		width: Math.min(maxWidth, Math.max(Math.min(240, maxWidth), cols * 8)),
		height: Math.min(560, Math.max(240, rows * 8))
	};
}

/** A click on a row of `stage`: open its row dialog in the flow, else pin the row */
export const pickRow = (ctx: RenderContext, stage: Stage) => (row: number) =>
	ctx.inspect ? ctx.inspect(row, stage) : ctx.pick(row);

/** Props RowStrips takes from the context */
export const stripProps = (ctx: RenderContext, stage: Stage) => ({
	lines: ctx.lines,
	focus: ctx.focus,
	hover: ctx.hover,
	onpick: pickRow(ctx, stage),
	onhover: ctx.setHover
});
