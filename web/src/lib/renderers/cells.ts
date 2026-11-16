/**
 * Cell and token columns in the flow (CellColumns): every cell (or token: readout tokens, then the
 * cells) of a row side by side, one narrow sub-column each, under one header button per
 * sub-column (CellHeader). Layout and labels only.
 */
import { nr } from '#lib/numbering.ts';
import type { Kind, TensorData } from '#lib/types.ts';

/** Shape kinds shown as side-by-side sub-columns in the flow */
export const CELL_KINDS = new Set<Kind>(['cell_vectors', 'token_vectors']);

/** a sub-column's width and the gap between two (px) */
export const SUB = { width: 40, gap: 2 };

/** the gap left of a token column where the flow's row bands show (a click there pins the row) */
export const BAND_GAP = 18;

/** Width of `count` sub-columns */
export const subWidth = (count: number) => count * SUB.width + Math.max(0, count - 1) * SUB.gap;

/** How many sub-columns a cell or token tensor (rows, batch, cells or tokens, dim) has: the valid ones */
export function subCount(kind: Kind, tensor: TensorData, readout: number, cellCount: number): number {
	const n = tensor.dims[2];
	return Math.min(n, kind === 'token_vectors' ? readout + cellCount : cellCount);
}

const SUBSCRIPT = '₀₁₂₃₄₅₆₇₈₉';
const subscript = (n: number) => [...String(n)].map((d) => SUBSCRIPT[Number(d)]).join('');

/** "CLS 1" for a readout token (the blog post's [CLS] tokens), "x₁x₂x₄" for a cell (its features, counted from 1) */
export const shortLabel = (features: number[] | null, readoutIndex: number | null) =>
	readoutIndex !== null ? `CLS ${nr(readoutIndex)}` : (features ?? []).map((f) => `x${subscript(nr(f))}`).join('');
