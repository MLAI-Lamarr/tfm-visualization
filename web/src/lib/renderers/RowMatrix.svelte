<script lang="ts">
	// One vector per row, signed values on a diverging scale: (rows, batch, dim), and one cell's or one
	// token's vector of cell / token kinds (the selected cell or token, views.ts); a residual add like its x.
	import { nr } from '#lib/numbering.ts';
	import ColorLegend from '#lib/viz/ColorLegend.svelte';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import RowStrips from '#lib/viz/RowStrips.svelte';
	import { focusMarks, heatmapSize, rowName, stripProps, stripWidth, type RendererProps } from './props.ts';
	import Unavailable from './Unavailable.svelte';
	import { PER_CELL, PER_TOKEN, rowView } from './views.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	// primitives: an equal selection after a context rebuild (hover) keeps the view, so nothing is redrawn
	const kind = $derived(ctx.kindOf(stage));
	const cell = $derived(ctx.cell);
	const token = $derived(ctx.token);
	const view = $derived(rowView(kind, tensor, { head: 0, cell, token }));
	const domain = $derived(view ? robustMax(view) : 1);
	const where = $derived(PER_CELL.has(kind) ? `${ctx.cellName(cell)}, ` : PER_TOKEN.has(kind) ? `${ctx.tokenName(token)}, ` : '');
	const colName = (c: number) =>
		view!.cols === ctx.featureNames.length && !where ? ctx.featureNames[c] : view!.cols === 1 ? stage.title : `dim ${nr(c)}`;
	const describe = (r: number, c: number, v: number) => [rowName(r, ctx), `${where}${colName(c)}: ${formatValue(v)}`];
	const label = $derived(view ? `${stage.title}: ${where}${view.rows} rows × ${view.cols} dimensions` : stage.title);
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
