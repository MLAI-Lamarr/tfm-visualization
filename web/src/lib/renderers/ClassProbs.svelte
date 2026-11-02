<script lang="ts">
	// (rows, batch, classes): one 100%-stacked bar per row, classes in fixed color order. Train
	// rows get a gray placeholder: their label is part of the input, so the output is no prediction.
	import { blocks, LAYOUT } from '#lib/layout.ts';
	import { rowMatrix } from '#lib/tensor.ts';
	import ClassLegend from '#lib/viz/ClassLegend.svelte';
	import { classColor } from '#lib/viz/colors.ts';
	import { theme } from '#lib/viz/theme.svelte.ts';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';
	import { focusMarks, pickRow, rowName, TRAIN_ROW_NOTE, type RendererProps } from './props.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	const FLOW_WIDTH = 50;
	const view = $derived(rowMatrix(tensor));
	const classes = $derived(ctx.classNames.length);
	const describe = (r: number) =>
		r < ctx.trainSize
			? [rowName(r, ctx), TRAIN_ROW_NOTE]
			: [rowName(r, ctx), ...ctx.classNames.map((name, k) => `${name}: ${(100 * view.get(r, k)).toFixed(1)}%`)];
	const rowList = (from: number, to: number) =>
		Array.from({ length: Math.min(to, view.rows) - from }, (_, i) => from + i);
	const largeHeight = $derived(Math.min(560, Math.max(240, view.rows * 8)));
</script>

{#snippet bar(r: number, height: number)}
	<button
		class="bar"
		class:pinned={r === ctx.focus}
		class:hovered={r === ctx.hover && r !== ctx.focus}
		style:height="{height}px"
		aria-label={describe(r).join(', ')}
		onpointermove={(e) => {
			tooltip.show(e, describe(r));
			ctx.setHover(r);
		}}
		onpointerleave={() => {
			tooltip.hide();
			ctx.setHover(null);
		}}
		onclick={() => pickRow(ctx, stage)(r)}
	>
		{#if r < ctx.trainSize}
			<span class="train" style:flex-grow="1"></span>
		{:else}
			{#each { length: classes } as _, k}
				<span style:flex-grow={view.get(r, k)} style:background={classColor(k, theme.dark)}></span>
			{/each}
		{/if}
	</button>
{/snippet}

{#if ctx.large}
	<div class="large" style:height="{largeHeight}px">
		{#each rowList(0, view.rows) as r}
			{#if r === ctx.trainSize}<div class="split"></div>{/if}
			{@render bar(r, largeHeight / view.rows)}
		{/each}
		<span class="marker" style:top="{((ctx.focus + 0.5) / view.rows) * 100}%">{focusMarks(ctx)[0].label}</span>
	</div>
	<ClassLegend names={ctx.classNames} />
{:else}
	<div class="flow" style:width="{FLOW_WIDTH * ctx.scale}px">
		{#each blocks(ctx.lines) as b}
			{#if b.kind === 'space'}
				<div style:height="{b.height}px"></div>
			{:else}
				{#each rowList(b.from, b.to) as r}{@render bar(r, LAYOUT.row)}{/each}
			{/if}
		{/each}
	</div>
{/if}

<style>
	.flow,
	.large {
		display: flex;
		flex-direction: column;
	}
	.large {
		position: relative;
		width: 420px;
	}
	.bar {
		all: unset;
		display: flex;
		gap: 1px;
		cursor: pointer;
		padding: 1px 0;
		box-sizing: border-box;
	}
	.bar span {
		flex-basis: 0;
		min-width: 0;
		border-radius: 1px;
	}
	.bar .train {
		background: var(--band-hover);
		border: 1px dashed var(--axis);
	}
	.bar.pinned {
		outline: 1px solid var(--text);
	}
	.bar.hovered {
		outline: 1px dashed var(--muted);
	}
	.bar:focus-visible {
		outline: 2px solid var(--accent);
	}
	.split {
		border-top: 1px solid var(--text);
	}
	.marker {
		position: absolute;
		right: 100%;
		transform: translateY(-50%);
		margin-right: 3px;
		font-size: 9px;
		line-height: 1;
		pointer-events: none;
	}
</style>
