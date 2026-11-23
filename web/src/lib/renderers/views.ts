/**
 * The row-aligned matrix (rows × values) each kind shows for the current selection: a head, a
 * cell (feature group) and a token. Indexing only, no computation. Shared by the renderers, the
 * breakdown math and the row dialog, so they all read the same numbers.
 */
import { at, headMatrix, rowMatrix, type MatrixView } from '#lib/tensor.ts';
import type { Kind, TensorData } from '#lib/types.ts';

export interface Selection {
	head: number;
	/** cell (feature group) of cell kinds */
	cell: number;
	/** token of token kinds: readout tokens first, then one per cell */
	token: number;
}

/** Kinds with a heads axis, shown one head at a time; consecutive stages of these kinds share the head pager. */
export const PER_HEAD = new Set<Kind>([
	'head_vectors',
	'query',
	'key',
	'value',
	'attention_scores',
	'attention_probs',
	'attention_context',
	'cell_head_vectors',
	'token_head_vectors',
	'token_attention',
	'point_head_vectors',
	'point_row_attention',
	'row_point_attention'
]);

/** Kinds that show one cell: their part gets the cell pager */
export const PER_CELL = new Set<Kind>([
	'cell_vectors',
	'cell_head_vectors',
	'point_vectors',
	'point_head_vectors',
	'point_row_attention',
	'row_point_attention',
	'induced_attention'
]);

/** Kinds that show one token of a row: their part gets the token pager */
export const PER_TOKEN = new Set<Kind>(['token_vectors', 'token_head_vectors', 'token_attention']);

/** Attention kinds drawn as row-aligned strips over their keys (RowAttention) */
export const ROW_ATTENTION = new Set<Kind>(['token_attention', 'point_row_attention', 'row_point_attention']);

/**
 * rows × values for kind `kind` (a shape kind: callers resolve residual_add first, see
 * structure.ts shapeKind): row and head kinds as before; cell kinds at `sel.cell`; token kinds
 * at `sel.token` (null when this tensor has no such token: the last row block updates only the
 * readout tokens); induced attention as rows × points. Null for kinds that are not per row
 * (inducing points, per-head scalars, masks).
 */
export function rowView(kind: Kind, t: TensorData, sel: Selection): MatrixView | null {
	const d = t.dims;
	switch (kind) {
		case 'row_vectors':
		case 'add_norm':
		case 'class_probs':
		case 'residual_add':
			return d.length === 3 ? rowMatrix(t) : null;
		case 'target_values': // (rows, batch): one value per row
			return d.length === 2 ? { rows: d[0], cols: 1, get: (r) => at(t, r, 0) } : null;
		case 'quantiles': // (rows, batch, quantiles)
			return d.length === 3 ? rowMatrix(t) : null;
		case 'head_vectors':
		case 'query':
		case 'key':
		case 'value':
		case 'attention_scores':
		case 'attention_probs':
		case 'attention_context':
			return headMatrix(t, sel.head);
		case 'cell_vectors': // (rows, batch, cells, dim)
			return sel.cell < d[2] ? { rows: d[0], cols: d[3], get: (r, c) => at(t, r, 0, sel.cell, c) } : null;
		case 'token_vectors': // (rows, batch, tokens, dim)
			return sel.token < d[2] ? { rows: d[0], cols: d[3], get: (r, c) => at(t, r, 0, sel.token, c) } : null;
		case 'cell_head_vectors': // (batch, cells, heads, rows, dim)
			return sel.cell < d[1] ? { rows: d[3], cols: d[4], get: (r, c) => at(t, 0, sel.cell, sel.head, r, c) } : null;
		case 'token_head_vectors': // (rows, batch, heads, tokens, dim)
			return sel.token < d[3] ? { rows: d[0], cols: d[4], get: (r, c) => at(t, r, 0, sel.head, sel.token, c) } : null;
		case 'token_attention': // (rows, batch, heads, queries, tokens): the selected query token over all tokens
			return sel.token < d[3] ? { rows: d[0], cols: d[4], get: (r, c) => at(t, r, 0, sel.head, sel.token, c) } : null;
		case 'point_row_attention': // (batch, cells, heads, points, rows), shown per row: rows × points
			return sel.cell < d[1] ? { rows: d[4], cols: d[3], get: (r, c) => at(t, 0, sel.cell, sel.head, c, r) } : null;
		case 'row_point_attention': // (batch, cells, heads, rows, points)
			return sel.cell < d[1] ? { rows: d[3], cols: d[4], get: (r, c) => at(t, 0, sel.cell, sel.head, r, c) } : null;
		case 'induced_attention': // (batch, cells, rows, rows): the selected cell's queries × keys
			return sel.cell < d[1] ? { rows: d[2], cols: d[3], get: (r, c) => at(t, 0, sel.cell, r, c) } : null;
		default:
			return null;
	}
}

/** One row's values (null if the kind is not per row; a per-head scalar or vector is its head's, the
 * same for every row) */
export function rowValues(kind: Kind, t: TensorData, row: number, sel: Selection): number[] | null {
	if (kind === 'head_scalars') return [at(t, 0, sel.head)];
	if (kind === 'head_channels') return Array.from({ length: t.dims[2] }, (_, c) => at(t, 0, sel.head, c));
	const view = rowView(kind, t, sel);
	return view && Array.from({ length: view.cols }, (_, c) => view.get(row, c));
}

/** The pinned row's full token × token attention (queries × keys) of one head, or null */
export function tokenMatrix(t: TensorData, row: number, head: number): MatrixView {
	const [, , , queries, tokens] = t.dims;
	return { rows: queries, cols: tokens, get: (q, k) => at(t, row, 0, head, q, k) };
}

/** points × values of one cell (and head) for the inducing-point kinds, or null */
export function pointView(kind: Kind, t: TensorData, sel: Selection): MatrixView | null {
	const d = t.dims;
	if (kind === 'point_vectors' && sel.cell < d[1]) {
		return { rows: d[2], cols: d[3], get: (p, c) => at(t, 0, sel.cell, p, c) };
	}
	if (kind === 'point_head_vectors' && sel.cell < d[1]) {
		return { rows: d[3], cols: d[4], get: (p, c) => at(t, 0, sel.cell, sel.head, p, c) };
	}
	return null;
}
