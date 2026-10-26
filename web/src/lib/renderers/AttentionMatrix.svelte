<script lang="ts">
	// (batch, heads, rows, rows): queries (rows) x keys (columns) for the selected head. Only
	// train rows can be keys. Non-negative maps use a sequential scale, signed maps (scores) a
	// diverging one. Probability maps (every value in [0, 1]) also draw lines, in the flow, from the
	// hovered (or pinned) row to the train rows it attends to.
	import { headMatrix, type MatrixView } from '#lib/tensor.ts';
	import AttentionArcs from '#lib/viz/AttentionArcs.svelte';
	import ColorLegend from '#lib/viz/ColorLegend.svelte';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import RowStrips from '#lib/viz/RowStrips.svelte';
	import AttentionBars from './AttentionBars.svelte';
	import { focusMarks, heatmapSize, rowName, stripProps, type RendererProps } from './props.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	const ARC_WIDTH = 28;
	const STRIP_WIDTH = 64;

	const view = $derived(headMatrix(tensor, ctx.head));
	const signed = $derived.by(() => {
		for (let r = 0; r < view.rows; r++) for (let c = 0; c < view.cols; c++) if (view.get(r, c) < 0) return true;
		return false;
	});
	const probabilities = $derived.by(() => {
		for (let r = 0; r < view.rows; r++) for (let c = 0; c < view.cols; c++) if (!(view.get(r, c) <= 1)) return false;
		return !signed;
	});
	const kind = $derived(signed ? 'diverging' : 'sequential');
	const domain = $derived(robustMax(view, ctx.trainSize));
	/** keys restricted to the train rows */
	const trainKeys = $derived<MatrixView>({ rows: view.rows, cols: Math.min(ctx.trainSize, view.cols), get: view.get });
	const describe = (r: number, c: number, v: number) => [
		`${rowName(r, ctx)} → row ${c}`,
		`head ${ctx.head}: ${formatValue(v)}`,
		...(c >= ctx.trainSize ? ['key is a test row: masked'] : [])
	];
	const label = $derived(`${stage.title}, head ${ctx.head}: ${view.rows} queries × ${view.cols} keys`);
</script>

{#if ctx.large}
	<Heatmap {view} {kind} {domain} {...heatmapSize(view.rows, view.cols)} splitRow={ctx.trainSize}
		splitCol={ctx.trainSize} shadeFromCol={ctx.trainSize} focus={focusMarks(ctx)} onpick={ctx.pick}
		{label} {describe} />
	<ColorLegend {kind} {domain} />
	<div class="bars"><AttentionBars {view} row={ctx.focus} {ctx} title={stage.title} /></div>
{:else}
	<div class="flow">
		{#if probabilities}
			<AttentionArcs view={trainKeys} lines={ctx.lines} row={ctx.hover ?? ctx.focus} trainSize={ctx.trainSize}
				width={ARC_WIDTH} />
		{/if}
		<RowStrips view={trainKeys} {kind} {domain} width={STRIP_WIDTH} {describe} {label} {...stripProps(ctx)} />
	</div>
{/if}

<style>
	.bars {
		margin-top: 12px;
	}
	.flow {
		display: flex;
	}
</style>
