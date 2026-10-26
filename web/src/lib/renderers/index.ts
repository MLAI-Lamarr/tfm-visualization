/** Renderer name (view spec) -> component. tests/test_view.py checks each name has a file here. */
import type { Component } from 'svelte';
import type { Renderer } from '#lib/types.ts';
import AttentionMatrix from './AttentionMatrix.svelte';
import ClassProbs from './ClassProbs.svelte';
import FeatureMask from './FeatureMask.svelte';
import HeadMatrix from './HeadMatrix.svelte';
import type { RendererProps } from './props.ts';
import RowMatrix from './RowMatrix.svelte';

export const RENDERERS: Record<Renderer, Component<RendererProps>> = {
	AttentionMatrix,
	ClassProbs,
	FeatureMask,
	HeadMatrix,
	RowMatrix
};

/** Renderers that show one attention head at a time; consecutive stages using them form a head stack. */
export const PER_HEAD = new Set<Renderer>(['HeadMatrix', 'AttentionMatrix']);
