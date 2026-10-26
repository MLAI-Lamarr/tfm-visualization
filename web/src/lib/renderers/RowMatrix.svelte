<script lang="ts">
	// (rows, batch, dim): one strip per row, signed values on a diverging scale.
	import { rowMatrix } from '#lib/tensor.ts';
	import ColorLegend from '#lib/viz/ColorLegend.svelte';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import { focusMarks, heatmapSize, rowName, type RendererProps } from './props.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	const view = $derived(rowMatrix(tensor));
	const domain = $derived(robustMax(view));
	const size = $derived(heatmapSize(view.rows, view.cols, ctx));
	const colName = (c: number) =>
		view.cols === ctx.featureNames.length ? ctx.featureNames[c] : `dim ${c}`;
</script>

<Heatmap
	{view}
	kind="diverging"
	{domain}
	{...size}
	splitRow={ctx.trainSize}
	focus={focusMarks(ctx)}
	onpick={ctx.pick}
	label={`${stage.title}: ${view.rows} rows × ${view.cols} dimensions`}
	describe={(r, c, v) => [rowName(r, ctx), `${colName(c)}: ${formatValue(v)}`]}
/>
<ColorLegend kind="diverging" {domain} />
