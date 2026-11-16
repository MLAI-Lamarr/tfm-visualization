/** Kind (what a stage's output is) -> the component that shows it. */
import type { Component } from 'svelte';
import type { Kind } from '#lib/types.ts';
import AttentionMatrix from './AttentionMatrix.svelte';
import ClassProbs from './ClassProbs.svelte';
import FeatureMask from './FeatureMask.svelte';
import HeadMatrix from './HeadMatrix.svelte';
import HeadScalars from './HeadScalars.svelte';
import PointMatrix from './PointMatrix.svelte';
import type { RendererProps } from './props.ts';
import RowAttention from './RowAttention.svelte';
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
	residual_add: RowMatrix, // drawn like its x: row, cell or token vectors (ctx.kindOf)
	head_scalars: HeadScalars,
	cell_vectors: RowMatrix,
	cell_head_vectors: HeadMatrix,
	token_vectors: RowMatrix,
	token_head_vectors: HeadMatrix,
	token_attention: RowAttention,
	point_vectors: PointMatrix,
	point_head_vectors: PointMatrix,
	point_row_attention: RowAttention,
	row_point_attention: RowAttention,
	induced_attention: RowMatrix // provisional: rows × rows strips of the selected cell (AttentionMatrix in step 3)
};

export { PER_CELL, PER_HEAD, PER_TOKEN, rowValues, rowView } from './views.ts';
