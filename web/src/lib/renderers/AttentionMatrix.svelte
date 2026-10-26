<script lang="ts">
	// (batch, heads, rows, rows): queries (rows) x keys (columns) for the selected head. Keys
	// right of the split are test rows, which no query may attend to. Non-negative maps
	// (probabilities) use a sequential scale, signed maps (scores) a diverging one.
	import { headMatrix } from '#lib/tensor.ts';
	import ColorLegend from '#lib/viz/ColorLegend.svelte';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import AttentionBars from './AttentionBars.svelte';
	import { focusMarks, heatmapSize, rowName, type RendererProps } from './props.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	const view = $derived(headMatrix(tensor, ctx.head));
	const signed = $derived.by(() => {
		for (let r = 0; r < view.rows; r++) for (let c = 0; c < view.cols; c++) if (view.get(r, c) < 0) return true;
		return false;
	});
	const kind = $derived(signed ? 'diverging' : 'sequential');
	const domain = $derived(robustMax(view, ctx.trainSize));
	const size = $derived(heatmapSize(view.rows, view.cols, ctx));
</script>

<Heatmap
	{view}
	{kind}
	{domain}
	{...size}
	splitRow={ctx.trainSize}
	splitCol={ctx.trainSize}
	shadeFromCol={ctx.trainSize}
	focus={focusMarks(ctx)}
	onpick={ctx.pick}
	label={`${stage.title}, head ${ctx.head}: ${view.rows} queries × ${view.cols} keys`}
	describe={(r, c, v) => [
		`${rowName(r, ctx)} → row ${c}`,
		`head ${ctx.head}: ${formatValue(v)}`,
		...(c >= ctx.trainSize ? ['key is a test row: masked'] : [])
	]}
/>
<ColorLegend {kind} {domain} />
{#if ctx.large}
	<div class="bars">
		<AttentionBars {view} row={ctx.focusTest} {ctx} title={stage.title} />
		<AttentionBars {view} row={ctx.focusTrain} {ctx} title={stage.title} />
	</div>
{/if}

<style>
	.bars {
		display: grid;
		gap: 12px;
		margin-top: 12px;
	}
</style>
