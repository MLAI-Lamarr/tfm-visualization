import type { Stage, TensorData } from '#lib/types.ts';

/** Where and how a stage is shown; the same for every renderer. */
export interface RenderContext {
	trainSize: number;
	classNames: string[];
	featureNames: string[];
	head: number;
	focusTrain: number;
	focusTest: number;
	/** make a row the focused train or test row */
	pick: (row: number) => void;
	/** compact card or enlarged dialog */
	large: boolean;
}

export interface RendererProps {
	tensor: TensorData;
	stage: Stage;
	ctx: RenderContext;
}

export const rowName = (r: number, ctx: RenderContext) => `Row ${r} (${r < ctx.trainSize ? 'train' : 'test'})`;

export const focusMarks = (ctx: RenderContext) => [
	{ row: ctx.focusTrain, label: 'tr' },
	{ row: ctx.focusTest, label: 'te' }
];

/** Heatmap size: compact cards are fixed; enlarged views give each row and column room. */
export function heatmapSize(rows: number, cols: number, ctx: RenderContext) {
	if (!ctx.large) return { width: 150, height: 120 };
	return { width: Math.min(880, Math.max(240, cols * 8)), height: Math.min(560, Math.max(240, rows * 8)) };
}
