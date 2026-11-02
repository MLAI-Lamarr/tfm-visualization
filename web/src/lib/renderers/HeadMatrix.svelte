<script lang="ts">
	// (batch, heads, rows, dim): the selected head's rows x head_dim matrix.
	import { nr } from '#lib/numbering.ts';
	import { headMatrix } from '#lib/tensor.ts';
	import ColorLegend from '#lib/viz/ColorLegend.svelte';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import RowStrips from '#lib/viz/RowStrips.svelte';
	import { focusMarks, heatmapSize, rowName, stripProps, stripWidth, type RendererProps } from './props.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	// a number: an equal head after a context rebuild (hover) keeps the view, so nothing is redrawn
	const head = $derived(ctx.head);
	const view = $derived(headMatrix(tensor, head));
	const domain = $derived(robustMax(view));
	const describe = (r: number, c: number, v: number) => [rowName(r, ctx), `head ${nr(ctx.head)}, dim ${nr(c)}: ${formatValue(v)}`];
	const label = $derived(`${stage.title}, head ${nr(ctx.head)}: ${view.rows} rows × ${view.cols} dimensions`);
</script>

{#if ctx.large}
	<Heatmap {view} kind="diverging" {domain} {...heatmapSize(view.rows, view.cols, ctx.scale)} splitRow={ctx.trainSize}
		focus={focusMarks(ctx)} onpick={ctx.pick} {label} {describe} />
	<ColorLegend kind="diverging" {domain} />
{:else}
	<RowStrips {view} kind="diverging" {domain} width={stripWidth(view.cols, ctx)} {describe} {label} {...stripProps(ctx, stage)} />
{/if}
