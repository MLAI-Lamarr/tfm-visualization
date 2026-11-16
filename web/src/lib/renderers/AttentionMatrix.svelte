<script lang="ts">
	// (batch, heads, rows, rows): queries (rows) x keys (columns) for the selected head. Only
	// train rows can be keys; the other key columns are shaded. Non-negative maps use a sequential
	// scale, signed maps (scores) a diverging one. In the flow the whole matrix stands on its own,
	// centered on the rows over a plain background (no row bands), with the pinned query row
	// (else the first test row) outlined: scores get arrows from its Q sub-strip and from the
	// listed key rows' K sub-strips (to the left), probabilities one softmax arrow from the scores
	// row. When the row was pinned by a click in the attention matrix, the value arrows (from the
	// key rows' V sub-strips into its row) run around the top of the scores matrix. Click a matrix
	// row to pin it; hovering only shows the cell's value. A headline sits above each matrix. Wide
	// ribbons carry the attention matrix's rows on to the rows listed in the next column.
	import { nr } from '#lib/numbering.ts';
	import { linesHeight } from '#lib/layout.ts';
	import { headMatrix } from '#lib/tensor.ts';
	import ColorLegend from '#lib/viz/ColorLegend.svelte';
	import { formatValue, robustMax, rowScaled } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import RowArrows from '#lib/viz/RowArrows.svelte';
	import RowRibbons from '#lib/viz/RowRibbons.svelte';
	import AttentionBars from './AttentionBars.svelte';
	import { focusMarks, heatmapSize, rowName, type RendererProps } from './props.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	/** matrix side in the flow */
	const SIZE = 320;
	/** the headline above each matrix in the flow, by kind */
	const HEADLINE: Record<string, string> = { attention_scores: 'Q K Matrix', attention_probs: 'Attention Matrix' };
	/** the value arrows' route above the scores matrix (above its headline) */
	const AROUND = 28;
	/** room left of the matrix for the arrows; they start at the previous column (COLUMN_GAP left) */
	const GUTTER = { attention_scores: 64, attention_probs: 44 } as Record<string, number>;
	const COLUMN_GAP = 6;
	/** room right of the attention matrix for the ribbons to the next column */
	const RIBBONS = 140;

	// a number: an equal head after a context rebuild (hover) keeps the view, so nothing is redrawn
	const head = $derived(ctx.head);
	const view = $derived(headMatrix(tensor, head));
	const signed = $derived.by(() => {
		for (let r = 0; r < view.rows; r++) for (let c = 0; c < view.cols; c++) if (view.get(r, c) < 0) return true;
		return false;
	});
	/** scores are colored per query row (its own min … max over the train keys): the softmax ignores a
	 * row's common offset, and a shared scale would hide the differences within rows (Kumo Tabular's
	 * length scale gives whole rows large offsets) */
	const perRow = $derived(stage.kind === 'attention_scores');
	const colors = $derived(perRow ? rowScaled(view, ctx.trainSize) : view);
	const kind = $derived(perRow ? 'sequential' : signed ? 'diverging' : 'sequential');
	const domain = $derived(perRow ? 1 : robustMax(view, ctx.trainSize));
	const describe = (r: number, c: number) => [
		`${rowName(r, ctx)} → row ${nr(c)}`,
		`head ${nr(ctx.head)}: ${formatValue(view.get(r, c))}`,
		...(c >= ctx.trainSize ? ['key is a test row: masked'] : [])
	];
	const label = $derived(`${stage.title}, head ${nr(ctx.head)}: ${view.rows} queries × ${view.cols} keys`);

	const gutter = $derived(GUTTER[stage.kind] ?? 0);
	const height = $derived(Math.max(linesHeight(ctx.lines), SIZE));
	const top = $derived((height - SIZE) / 2);
	/** the query row the arrows point to */
	const target = $derived(top + ((ctx.focus + 0.5) / view.rows) * SIZE);
	/** scores whose attention matrix (the next column) pinned the row: value arrows into that matrix */
	const values = $derived(
		stage.kind === 'attention_scores' &&
			ctx.pinnedFrom?.kind === 'attention_probs' &&
			ctx.pinnedFrom.inputs?.scores === stage.id
	);
	const pick = (row: number) => ctx.pick(row, stage);
</script>

{#if ctx.large}
	<Heatmap view={colors} {kind} {domain} {...heatmapSize(view.rows, view.cols)} splitRow={ctx.trainSize}
		splitCol={ctx.trainSize} shadeFromCol={ctx.trainSize} focus={focusMarks(ctx)} onpick={ctx.pick}
		{label} {describe} />
	{#if perRow}
		<p class="per-row" data-testid="per-row-colors">
			Colors per query row, from its lowest to its highest score over the train keys: the softmax sees only
			the differences within a row. Hover a cell for its score.
		</p>
	{:else}
		<ColorLegend {kind} {domain} />
	{/if}
	<div class="bars"><AttentionBars {view} row={ctx.focus} {ctx} title={stage.title} /></div>
{:else}
	<!-- no row bands here: clicks next to the matrix don't pin a row (components/Flow.svelte) -->
	<div class="flow" data-no-bands style:height="{height}px">
		{#if stage.kind === 'attention_scores'}
			<RowArrows lines={ctx.lines} keyCount={ctx.trainSize} at={1 / 2} {target} width={gutter} reach={COLUMN_GAP}
				tone="key" query={ctx.focus} />
			{#if values}
				<!-- from the V sub-strips, around the top of this matrix, to the attention matrix -->
				<div class="over">
					<RowArrows lines={ctx.lines} keyCount={ctx.trainSize} at={5 / 6} {target}
						width={gutter + SIZE + COLUMN_GAP + GUTTER.attention_probs} reach={COLUMN_GAP} tone="value"
						braces={false} around={{ from: gutter, to: gutter + SIZE + COLUMN_GAP, y: top - AROUND }} />
				</div>
			{/if}
		{:else if stage.kind === 'attention_probs'}
			<svg class="link" width={gutter} {height} aria-hidden="true">
				<path class="under" d="M {-COLUMN_GAP} {target} L {gutter - 1} {target}" />
				<path d="M {-COLUMN_GAP} {target} L {gutter - 1} {target}" />
				<path class="head" d="M {gutter - 7} {target - 3} L {gutter - 1} {target} L {gutter - 7} {target + 3} z" />
				<text x={(gutter - COLUMN_GAP) / 2} y={target + 11}>softmax</text>
			</svg>
		{/if}
		<div class="matrix" style:margin-top="{top}px">
			{#if HEADLINE[stage.kind]}<div class="headline">{HEADLINE[stage.kind]}</div>{/if}
			<Heatmap view={colors} {kind} {domain} width={SIZE} height={SIZE} splitRow={ctx.trainSize} splitCol={ctx.trainSize}
				shadeFromCol={ctx.trainSize} focus={[{ row: ctx.focus }]} onpick={pick} {label}
				{describe} />
		</div>
		{#if stage.kind === 'attention_probs'}
			<!-- every row of the matrix flows on to the rows listed in the next column -->
			<RowRibbons lines={ctx.lines} rows={view.rows} {top} size={SIZE} width={RIBBONS} reach={COLUMN_GAP} {height} />
		{/if}
	</div>
{/if}

<style>
	.per-row {
		margin: 4px 0 0;
		font-size: 12px;
		color: var(--muted);
		max-width: 560px;
	}
	.bars {
		margin-top: 12px;
	}
	.flow {
		position: relative;
		display: flex;
		align-items: flex-start;
		/* hide the flow's row bands here and in the gaps to the neighboring columns */
		background: var(--bg);
		box-shadow: -6px 0 0 var(--bg), 6px 0 0 var(--bg);
	}
	/* the value arrows reach into the next column: above its background, but not its clicks (nor
	   this matrix's) */
	.over {
		position: absolute;
		left: 0;
		top: 0;
		z-index: 1;
		pointer-events: none;
	}
	.matrix {
		position: relative;
	}
	/* above the matrix, outside the layout so the matrix stays centered on the rows */
	.headline {
		position: absolute;
		bottom: 100%;
		left: 0;
		margin-bottom: 4px;
		font-size: 12px;
		font-weight: 600;
		white-space: nowrap;
	}
	.link {
		display: block;
		flex: none;
		overflow: visible;
		pointer-events: none;
	}
	.link path {
		fill: none;
		stroke: var(--series-1);
		stroke-width: 2.5px;
	}
	.link path.under {
		stroke: var(--bg);
		stroke-width: 5.5px;
	}
	.link .head {
		fill: var(--series-1);
		stroke: none;
	}
	.link text {
		font-size: 9px;
		fill: var(--muted);
		text-anchor: middle;
	}
</style>
