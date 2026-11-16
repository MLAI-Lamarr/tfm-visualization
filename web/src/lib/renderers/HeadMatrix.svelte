<script lang="ts">
	// One head's vector per row: (batch, heads, rows, dim), and of cell / token kinds the selected
	// cell's or token's (views.ts).
	import { nr } from '#lib/numbering.ts';
	import ColorLegend from '#lib/viz/ColorLegend.svelte';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import RowStrips from '#lib/viz/RowStrips.svelte';
	import { focusMarks, heatmapSize, rowName, stripProps, stripWidth, type RendererProps } from './props.ts';
	import Unavailable from './Unavailable.svelte';
	import { PER_CELL, PER_TOKEN, rowView } from './views.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	// numbers: an equal selection after a context rebuild (hover) keeps the view, so nothing is redrawn
	const head = $derived(ctx.head);
	const cell = $derived(ctx.cell);
	const token = $derived(ctx.token);
	const view = $derived(rowView(stage.kind, tensor, { head, cell, token }));
	const domain = $derived(view ? robustMax(view) : 1);
	const where = $derived(
		PER_CELL.has(stage.kind) ? `${ctx.cellName(cell)}, ` : PER_TOKEN.has(stage.kind) ? `${ctx.tokenName(token)}, ` : ''
	);
	const describe = (r: number, c: number, v: number) => [rowName(r, ctx), `${where}head ${nr(ctx.head)}, dim ${nr(c)}: ${formatValue(v)}`];
	const label = $derived(view ? `${stage.title}, ${where}head ${nr(ctx.head)}: ${view.rows} rows × ${view.cols} dimensions` : stage.title);
</script>

{#if !view}
	<Unavailable {stage} {ctx} />
{:else if ctx.large}
	<Heatmap {view} kind="diverging" {domain} {...heatmapSize(view.rows, view.cols, ctx.scale)} splitRow={ctx.trainSize}
		focus={focusMarks(ctx)} onpick={ctx.pick} {label} {describe} />
	<ColorLegend kind="diverging" {domain} />
{:else}
	<RowStrips {view} kind="diverging" {domain} width={stripWidth(view.cols, ctx)} {describe} {label} {...stripProps(ctx, stage)} />
{/if}
