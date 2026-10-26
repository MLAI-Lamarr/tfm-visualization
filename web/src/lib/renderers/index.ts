/** Kind (what a stage's output is) -> the component that shows it. */
import type { Component } from 'svelte';
import type { Kind } from '#lib/types.ts';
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
	add_norm: RowMatrix
};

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
