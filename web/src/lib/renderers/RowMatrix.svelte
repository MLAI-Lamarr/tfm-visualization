<script lang="ts">
	// (rows, batch, dim): one strip per row, signed values on a diverging scale.
	import { nr } from '#lib/numbering.ts';
	import { rowMatrix } from '#lib/tensor.ts';
	import ColorLegend from '#lib/viz/ColorLegend.svelte';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import RowStrips from '#lib/viz/RowStrips.svelte';
	import { focusMarks, heatmapSize, rowName, stripProps, stripWidth, type RendererProps } from './props.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	const view = $derived(rowMatrix(tensor));
	const domain = $derived(robustMax(view));
	const colName = (c: number) =>
		view.cols === ctx.featureNames.length ? ctx.featureNames[c] : view.cols === 1 ? stage.title : `dim ${nr(c)}`;
	const describe = (r: number, c: number, v: number) => [rowName(r, ctx), `${colName(c)}: ${formatValue(v)}`];
	const label = $derived(`${stage.title}: ${view.rows} rows × ${view.cols} dimensions`);
</script>

{#if ctx.large}
	<Heatmap {view} kind="diverging" {domain} {...heatmapSize(view.rows, view.cols, ctx.scale)} splitRow={ctx.trainSize}
		focus={focusMarks(ctx)} onpick={ctx.pick} {label} {describe} />
	<ColorLegend kind="diverging" {domain} />
{:else}
	<RowStrips {view} kind="diverging" {domain} width={stripWidth(view.cols, ctx)} {describe} {label} {...stripProps(ctx, stage)} />
{/if}
