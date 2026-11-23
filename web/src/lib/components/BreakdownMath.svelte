<script lang="ts">
	// The math of a stage's breakdown for one row: each step's formula followed by its values in the
	// first dimensions, columns aligned, so one dimension can be followed down through every step
	// (e.g. s₀ = x₀ + w · f(x)₀, then n₀ = (s₀ − μ) / σ). Steps with one value per row (mean, std)
	// show it once. Every number is a graph output, only indexed here.
	import Tex from '#lib/viz/Tex.svelte';
	import { nr } from '#lib/numbering.ts';
	import type { TensorData, Stage } from '#lib/types.ts';
	import { rowValues, type Selection } from '#lib/renderers/views.ts';
	import { formatValue } from '#lib/viz/domain.ts';

	let { steps, tensors, row, selection, rowLabel }: {
		steps: Stage[];
		tensors: TensorData[];
		row: number;
		/** the head, cell and token per-head, cell and token steps show */
		selection: Selection;
		rowLabel: string;
	} = $props();

	const DIMS = 6;
	/** each step's values for the row (steps that are not per row are left out) */
	const rowed = $derived(
		steps.flatMap((step, i) => {
			const values = rowValues(step.kind, tensors[i], row, selection);
			return values ? [{ step, values }] : [];
		})
	);
	const width = $derived(Math.max(...rowed.map((r) => r.values.length)));
	const shown = $derived(Math.min(DIMS, width));
	const lines = $derived(
		rowed.map(({ step, values }) => {
			const dims = values.length;
			const n = dims === 1 ? 1 : Math.min(shown, dims);
			return { step, scalar: dims === 1, dims, values: values.slice(0, n) };
		})
	);
</script>

<section class="math" data-testid="breakdown-math" aria-label="The computation for {rowLabel}">
	<div class="caption">
		<strong>The computation for {rowLabel}</strong>
		<span>first {shown} of {width} dimensions; follow one column down</span>
	</div>
	<div class="grid" style:grid-template-columns="auto auto auto repeat({shown}, auto) auto">
		<div class="head"></div>
		<div class="head"></div>
		<div class="head"></div>
		{#each { length: shown } as _, d}<div class="head num">d{nr(d)}</div>{/each}
		<div class="head"></div>
		{#each lines as line (line.step.id)}
			<div class="title">{line.step.title}</div>
			<div class="formula"><Tex tex={line.step.formula} /></div>
			<div class="eq">=</div>
			{#if line.scalar}
				<div class="num scalar" style:grid-column="span {shown}">{formatValue(line.values[0])}</div>
				<div class="more">{line.step.kind === 'head_scalars' ? 'one value per head' : 'one value per row'}</div>
			{:else}
				{#each line.values as v}<div class="num">{formatValue(v)}</div>{/each}
				<div class="more">… {line.dims} values{line.step.kind === 'head_channels' ? ', one vector per head' : ''}</div>
			{/if}
		{/each}
	</div>
</section>

<style>
	.math {
		border: 1px solid var(--border);
		border-radius: 8px;
		background: var(--surface);
		padding: 8px 12px 10px;
		margin-bottom: 14px;
	}
	.caption {
		display: flex;
		gap: 8px;
		flex-wrap: wrap;
		align-items: baseline;
		font-size: 12px;
		margin-bottom: 6px;
	}
	.caption span {
		color: var(--muted);
	}
	.grid {
		display: grid;
		column-gap: 12px;
		row-gap: 3px;
		align-items: baseline;
		overflow-x: auto;
	}
	.head {
		font-size: 10px;
		color: var(--muted);
	}
	.title {
		font-size: 11px;
		color: var(--muted);
		white-space: nowrap;
	}
	.formula {
		font: 12px var(--mono);
		white-space: nowrap;
	}
	.eq {
		font: 12px var(--mono);
		color: var(--muted);
	}
	.num {
		font: 12px var(--mono);
		font-variant-numeric: tabular-nums;
		text-align: right;
		white-space: nowrap;
	}
	.scalar {
		text-align: left;
	}
	.more {
		font-size: 11px;
		color: var(--muted);
		white-space: nowrap;
	}
</style>
