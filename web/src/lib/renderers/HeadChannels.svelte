<script lang="ts">
	// (batch, heads, dim): one vector per head, the same for every row (e.g. TabICLv2's per-channel query
	// scale s(log n)), as heads × channels with the selected head marked.
	import { nr } from '#lib/numbering.ts';
	import { at, type MatrixView } from '#lib/tensor.ts';
	import ColorLegend from '#lib/viz/ColorLegend.svelte';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import type { RendererProps } from './props.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	const head = $derived(ctx.head);
	const view: MatrixView = $derived({ rows: tensor.dims[1], cols: tensor.dims[2], get: (h, c) => at(tensor, 0, h, c) });
	const domain = $derived(robustMax(view));
	const describe = (h: number, c: number, v: number) => [`head ${nr(h)}`, `channel ${nr(c)}: ${formatValue(v)}`];
	const label = $derived(`${stage.title}: ${view.rows} heads × ${view.cols} channels, the same for every row`);
	const cell = $derived(ctx.large ? 18 : 8);
</script>

<div class="head-channels">
	<Heatmap {view} kind="diverging" {domain} width={view.cols * cell} height={view.rows * cell}
		focus={[{ row: head, label: `head ${nr(head)}` }]} {label} {describe} />
	{#if ctx.large}<ColorLegend kind="diverging" {domain} />{/if}
</div>

<style>
	.head-channels {
		display: flex;
		flex-direction: column;
		gap: 6px;
	}
</style>
