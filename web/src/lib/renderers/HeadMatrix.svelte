<script lang="ts">
	// (batch, heads, rows, dim): the selected head's rows x head_dim matrix.
	import { headMatrix } from '#lib/tensor.ts';
	import ColorLegend from '#lib/viz/ColorLegend.svelte';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import { focusMarks, heatmapSize, rowName, type RendererProps } from './props.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	const view = $derived(headMatrix(tensor, ctx.head));
	const domain = $derived(robustMax(view));
	const size = $derived(heatmapSize(view.rows, view.cols, ctx));
</script>

<Heatmap
	{view}
	kind="diverging"
	{domain}
	{...size}
	splitRow={ctx.trainSize}
	focus={focusMarks(ctx)}
	onpick={ctx.pick}
	label={`${stage.title}, head ${ctx.head}: ${view.rows} rows × ${view.cols} dimensions`}
	describe={(r, c, v) => [rowName(r, ctx), `head ${ctx.head}, dim ${c}: ${formatValue(v)}`]}
/>
<ColorLegend kind="diverging" {domain} />
