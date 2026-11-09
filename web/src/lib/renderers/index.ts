/** Kind (what a stage's output is) -> the component that shows it. */
import type { Component } from 'svelte';
import { at, headMatrix, rowMatrix } from '#lib/tensor.ts';
import type { Kind, Stage, TensorData } from '#lib/types.ts';
import AttentionMatrix from './AttentionMatrix.svelte';
import ClassProbs from './ClassProbs.svelte';
import FeatureMask from './FeatureMask.svelte';
import HeadMatrix from './HeadMatrix.svelte';
import type { RendererProps } from './props.ts';
import RowMatrix from './RowMatrix.svelte';

export const RENDERERS: Record<Kind, Component<RendererProps>> = {
	row_vectors: RowMatrix,
	feature_mask: FeatureMask,
	head_vectors: HeadMatrix,
	class_probs: ClassProbs,
	query: HeadMatrix,
	key: HeadMatrix,
	value: HeadMatrix,
	attention_scores: AttentionMatrix,
	attention_probs: AttentionMatrix,
	attention_context: HeadMatrix,
	add_norm: RowMatrix,
	// Kinds of Kumo Tabular's graph. Until their renderers exist they fall back to RowMatrix, which
	// cannot show them; the app does not open that model yet (no model picker).
	residual_add: RowMatrix,
	head_scalars: RowMatrix,
	cell_vectors: RowMatrix,
	cell_head_vectors: RowMatrix,
	token_vectors: RowMatrix,
	token_head_vectors: RowMatrix,
	token_attention: RowMatrix,
	point_vectors: RowMatrix,
	point_head_vectors: RowMatrix,
	point_row_attention: RowMatrix,
	row_point_attention: RowMatrix
};

/** Whether the flow can draw a stage's output yet: the kinds of Kumo Tabular's encoder (cells, tokens,
 * inducing points) have no renderer so far, and a residual add draws like its x, i.e. only row vectors. */
export function drawable(stage: Stage, dims: number[]): boolean {
	if (stage.kind === 'residual_add') return dims.length === 3;
	return RENDERERS[stage.kind] !== RowMatrix || ['row_vectors', 'add_norm'].includes(stage.kind);
}

/** Kinds with a heads axis, shown one head at a time; consecutive stages of these kinds share the head pager. */
export const PER_HEAD = new Set<Kind>([
	'head_vectors',
	'query',
	'key',
	'value',
	'attention_scores',
	'attention_probs',
	'attention_context'
]);

/** One row's values of a stage's output (display indexing only): per-head kinds read `head`, a
 * per-head scalar is one value shared by every row; null for kinds that are not per row. */
export function rowValues(kind: Kind, t: TensorData, row: number, head: number): number[] | null {
	if (kind === 'head_scalars') return [at(t, 0, head)];
	if (PER_HEAD.has(kind)) {
		const view = headMatrix(t, head);
		return Array.from({ length: view.cols }, (_, c) => view.get(row, c));
	}
	if (t.dims.length !== 3) return null;
	const view = rowMatrix(t);
	return Array.from({ length: view.cols }, (_, c) => view.get(row, c));
}
