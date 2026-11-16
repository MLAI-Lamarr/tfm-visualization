<script lang="ts">
	// (batch, cells, rows, rows): how much each row reads from each train row through the selected
	// cell's inducing points (the head-averaged rollout, lib structure kind induced_attention). Drawn
	// like the attention matrix: in the flow it stands whole, centered on the rows, the pinned row
	// outlined, with arrows from the selected cell's sub-strip in the cells column (the pinned row's
	// and every listed train row's) into the pinned matrix row, and ribbons on to the rows of the
	// next column (they end at its left edge: running on across the readout tokens to the cell's
	// token would veil the whole column; the selected token is framed there). Click a matrix row to pin it; hovering shows the cell's value.
	// Enlarged: the larger matrix and the pinned row's bars over the train rows.
	import { nr } from '#lib/numbering.ts';
	import { linesHeight } from '#lib/layout.ts';
	import ColorLegend from '#lib/viz/ColorLegend.svelte';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import RowArrows from '#lib/viz/RowArrows.svelte';
	import RowRibbons from '#lib/viz/RowRibbons.svelte';
	import AttentionBars from './AttentionBars.svelte';
	import { SUB } from './cells.ts';
	import { focusMarks, heatmapSize, rowName, type RendererProps } from './props.ts';
	import Unavailable from './Unavailable.svelte';
	import { rowView } from './views.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	/** matrix side in the flow */
	const SIZE = 320;
	/** room left of the matrix for the arrows */
	const GUTTER = 56;
	/** gap to the previous column (same part) and to the next one (the next part's first column) */
	const COLUMN_GAP = 6;
	const PART_GAP = 12;
	/** room right of the matrix for the ribbons */
	const RIBBONS = 110;

	// numbers: an equal selection after a context rebuild (hover) keeps the view, so nothing is redrawn
	const cell = $derived(ctx.cell);
	const view = $derived(rowView(stage.kind, tensor, { head: 0, cell, token: 0 }));
	const domain = $derived(view ? robustMax(view, ctx.trainSize) : 1);
	const describe = (r: number, c: number) => [
		`${rowName(r, ctx)} → row ${nr(c)}`,
		`${ctx.cellName(cell)}: ${formatValue(view!.get(r, c))}`,
		...(c >= ctx.trainSize ? ['test row: no inducing point reads it'] : [])
	];
	const label = $derived(view ? `${stage.title}, ${ctx.cellName(cell)}: ${view.rows} rows × ${view.cols} rows` : stage.title);

	const height = $derived(Math.max(linesHeight(ctx.lines), SIZE));
	const top = $derived((height - SIZE) / 2);
	const target = $derived(view ? top + ((ctx.focus + 0.5) / view.rows) * SIZE : 0);
	/** the selected cell's sub-strip in the cells column to the left: its distance from that column's right edge */
	const fromRight = $derived((ctx.cellCount - 1 - cell) * (SUB.width + SUB.gap));
	const pick = (row: number) => ctx.pick(row, stage);
</script>

{#if !view}
	<Unavailable {stage} {ctx} />
{:else if ctx.large}
	<p class="what">
		How much each row reads from each train row through the inducing points of {ctx.cellName(cell)}: the
		rows ← points map times the points ← rows map, each averaged over the heads (an approximation: the
		output projection and the MLP mix the heads in between).
	</p>
	<Heatmap {view} kind="sequential" {domain} {...heatmapSize(view.rows, view.cols)} splitRow={ctx.trainSize}
		splitCol={ctx.trainSize} shadeFromCol={ctx.trainSize} focus={focusMarks(ctx)} onpick={ctx.pick} {label} {describe} />
	<ColorLegend kind="sequential" {domain} />
	<div class="bars"><AttentionBars {view} row={ctx.focus} {ctx} title={stage.title} heads="mean over heads" /></div>
{:else}
	<!-- no row bands here: clicks next to the matrix don't pin a row (components/Flow.svelte) -->
	<div class="flow" data-no-bands style:height="{height}px" data-testid="induced-matrix">
		<!-- from the selected cell's sub-strip: the pinned row's and every train row's -->
		<RowArrows lines={ctx.lines} keyCount={ctx.trainSize} at={1 / 2} {target} width={GUTTER}
			reach={COLUMN_GAP + fromRight} tone="key" query={ctx.focus} queryAt={1 / 2} letters={false} halo />
		<div class="matrix" style:margin-top="{top}px">
			<div class="headline">Column Attention · {ctx.cellName(cell).replace(/ ·.*/, '')}</div>
			<Heatmap {view} kind="sequential" {domain} width={SIZE} height={SIZE} splitRow={ctx.trainSize}
				splitCol={ctx.trainSize} shadeFromCol={ctx.trainSize} focus={[{ row: ctx.focus }]} onpick={pick} {label} {describe} />
		</div>
		<!-- every row of the matrix flows on to the rows of the next column -->
		<div class="over">
			<RowRibbons lines={ctx.lines} rows={view.rows} {top} size={SIZE} width={RIBBONS} reach={PART_GAP} {height} />
		</div>
	</div>
{/if}

<style>
	.what {
		margin: 0 0 8px;
		font-size: 13px;
		color: var(--muted);
		max-width: 720px;
	}
	.bars {
		margin-top: 12px;
	}
	.flow {
		position: relative;
		display: flex;
		align-items: flex-start;
		background: var(--bg);
		box-shadow: -6px 0 0 var(--bg), 6px 0 0 var(--bg);
	}
	.matrix {
		position: relative;
	}
	.headline {
		position: absolute;
		bottom: 100%;
		left: 0;
		margin-bottom: 4px;
		font-size: 12px;
		font-weight: 600;
		white-space: nowrap;
	}
	/* the ribbons reach into the next column: above it, never in the way of its clicks */
	.over {
		position: relative;
		z-index: 1;
		pointer-events: none;
	}
</style>
