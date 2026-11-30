<script lang="ts">
	// (rows, batch, heads, queries, tokens): attention within each row. In the flow, the pinned
	// row's whole query tokens × tokens matrix of the selected head, at a fixed place: centered on the
	// rows like the other matrices, so pinning another row never moves it. Arrows come from the pinned row's token sub-strips in the tokens
	// column to the left: the selected query token's (along the top of the row) and every key
	// token's (along its bottom), into the selected token's matrix row; a ribbon carries that row on
	// to the selected token in the next column. A click on a matrix row selects that query token;
	// hovering shows a cell's value. When the selected token is no query (the last encoder layer
	// updates only the readout tokens, so a cell is only a key there), the matrix still stands: the
	// query tokens' arrows run into it, the selected token's key column is framed and gets its own
	// arrow from below, with a note; there is no ribbon (the token has no output). Enlarged: RowAttention
	// (rows × tokens of the selected query, the pinned row's bars and matrix).
	import { LAYOUT, linesHeight, rowLineCenter } from '#lib/layout.ts';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import { nr } from '#lib/numbering.ts';
	import { BAND_GAP, SUB } from './cells.ts';
	import { rowName, type RendererProps } from './props.ts';
	import RowAttention from './RowAttention.svelte';
	import Unavailable from './Unavailable.svelte';
	import { tokenMatrix } from './views.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	/** a matrix cell's side */
	const CELL = 22;
	/** room left of the matrix for the arrows, and right of it for the ribbon */
	const GUTTER = 48;
	const RIBBON = 72;
	/** gap to the neighboring columns (same part) */
	const COLUMN_GAP = 6;
	const STEP = SUB.width + SUB.gap;
	const ROW = LAYOUT.row;

	// numbers: an equal selection after a context rebuild (hover) keeps the view, so nothing is redrawn
	const head = $derived(ctx.head);
	const focus = $derived(ctx.focus);
	const token = $derived(ctx.token);
	const queries = $derived(tensor.dims[3]);
	const tokens = $derived(tensor.dims[4]);
	const matrix = $derived(tokenMatrix(tensor, focus, head));
	const domain = $derived(robustMax(matrix));

	const height = $derived(Math.max(linesHeight(ctx.lines), queries * CELL + 20));
	const size = $derived({ width: tokens * CELL, height: queries * CELL });
	/** the pinned row's band (or the collapsed gap's line that hides it): its center, top and bottom */
	const center = $derived(rowLineCenter(ctx.lines, focus) ?? height / 2);
	const band = $derived({ top: center - ROW / 2 + 1, bottom: center + ROW / 2 - 1 });
	/** room above the matrix for its headline, below the column's title */
	const HEADLINE = 20;
	/** room below it for the arrow into a key column and the note (the selected token is only a key) */
	const BELOW = 56;
	/** fixed: centered on the rows (never on the pinned row), so it stands still while rows are pinned */
	const top = $derived(Math.max(HEADLINE, Math.min((height - size.height) / 2, height - size.height - BELOW)));
	/** the selected token is only a key here (the last encoder layer's queries are the readout tokens) */
	const asKey = $derived(token >= queries);
	/** the arrows enter at the selected query's row, or (as a key) at the matrix's middle */
	const target = $derived(asKey ? top + size.height / 2 : top + (token + 0.5) * CELL);

	/** sub-strip t's center in the tokens column to the left (x < 0: left of this column) */
	const subX = (t: number) => -COLUMN_GAP - (tokens - 1 - t) * STEP - SUB.width / 2;
	const into = (y: number) => {
		const x0 = -COLUMN_GAP;
		const mid = (x0 + GUTTER) / 2;
		return `L ${x0} ${y} C ${mid} ${y}, ${mid} ${target}, ${GUTTER - 1} ${target}`;
	};
	/** every key token drops to the row's bottom edge, which carries them on to the matrix */
	const keyPath = $derived(
		Array.from({ length: tokens }, (_, t) => `M ${subX(t)} ${center} L ${subX(t)} ${band.bottom}`).join(' ') +
			` M ${subX(0)} ${band.bottom} ${into(band.bottom)}`
	);
	/** the query token rises to the row's top edge; as a key, every query token does */
	const queryTokens = $derived(asKey ? Array.from({ length: queries }, (_, q) => q) : [token]);
	const queryPath = $derived(
		queryTokens.map((q) => `M ${subX(q)} ${center} L ${subX(q)} ${band.top}`).join(' ') +
			` M ${subX(Math.min(...queryTokens))} ${band.top} ${into(band.top)}`
	);
	/** as a key: the selected token drops below the matrix and rises into its key column */
	const keyColumn = $derived(GUTTER + (token + 0.5) * CELL);
	const below = $derived(top + size.height + 12);
	const selectedKeyPath = $derived(
		asKey
			? `M ${subX(token)} ${center} L ${subX(token)} ${below} L ${keyColumn} ${below} L ${keyColumn} ${top + size.height + 2}`
			: ''
	);
	/** the selected token's sub-strip in the next column, where the ribbon ends */
	const end = $derived({ x: GUTTER + size.width + RIBBON + COLUMN_GAP + BAND_GAP + token * STEP, top: band.top, bottom: band.bottom });
	/** the selected token's matrix row on to its sub-strip in the next column */
	const ribbon = $derived.by(() => {
		const x0 = GUTTER + size.width;
		const x1 = x0 + RIBBON + COLUMN_GAP + BAND_GAP + token * STEP;
		const mid = (x0 + x1) / 2;
		const [s0, s1, t0, t1] = [top + token * CELL + 1, top + (token + 1) * CELL - 1, band.top + 1, band.bottom - 1];
		return `M ${x0} ${s0} C ${mid} ${s0}, ${mid} ${t0}, ${x1} ${t0} L ${x1} ${t1} C ${mid} ${t1}, ${mid} ${s1}, ${x0} ${s1} Z`;
	});
	const gradient = `token-ribbon-${Math.random().toString(36).slice(2)}`;

	const describe = (q: number, k: number, v: number) => [
		`${rowName(focus, ctx)}, head ${nr(head)}`,
		`${ctx.tokenName(q)} → ${ctx.tokenName(k)}: ${formatValue(v)}`,
		...(q === token ? [] : [`click: select ${ctx.tokenName(q)}`])
	];
	const label = $derived(`${stage.title}, head ${nr(head)}, ${rowName(focus, ctx)}: ${queries} query tokens × ${tokens} tokens`);
</script>

{#if ctx.large}
	<RowAttention {tensor} {stage} {ctx} />
{:else if token >= tokens}
	<Unavailable {stage} {ctx} />
{:else}
	<div class="flow" data-no-bands style:height="{height}px" style:width="{GUTTER + size.width + RIBBON}px"
		data-testid="token-matrix">
		<svg class="decor" width={GUTTER + size.width + RIBBON} {height} aria-hidden="true">
			<defs>
				<linearGradient id={gradient} x1="0" x2="1" y1="0" y2="0">
					<stop offset="0%" style:stop-color="var(--series-1)" stop-opacity="0.6" />
					<stop offset="100%" style:stop-color="var(--series-1)" stop-opacity="0.4" />
				</linearGradient>
			</defs>
			<!-- halos of the background first: the arrows cross the colored token strips -->
			<path class="under" d={keyPath} />
			<path class="under query-under" d={queryPath} />
			{#if asKey}<path class="under query-under" d={selectedKeyPath} />{/if}
			<path class="keys" d={keyPath} />
			<path class="query" d={queryPath} />
			{#each queryTokens as q}<circle class="query-dot" cx={subX(q)} cy={center} r="3.5" />{/each}
			<path class="head" d="M {GUTTER - 7} {target - 3} L {GUTTER - 1} {target} L {GUTTER - 7} {target + 3} z" />
			{#if asKey}
				<path class="selected-key" d={selectedKeyPath} />
				<circle class="key-dot" cx={subX(token)} cy={center} r="3.5" />
				<path class="key-head" d="M {keyColumn - 4} {top + size.height + 9} L {keyColumn} {top + size.height + 2} L {keyColumn + 4} {top + size.height + 9} z" />
			{:else}
				<path class="ribbon" d={ribbon} fill="url(#{gradient})" />
				<!-- where it lands: the token's sub-strip in the pinned row, framed over a halo -->
				<rect class="landing-under" x={end.x - 1} y={end.top - 1} width={SUB.width + 2} height={end.bottom - end.top + 2} rx="2" />
				<rect class="landing" x={end.x - 1} y={end.top - 1} width={SUB.width + 2} height={end.bottom - end.top + 2} rx="2" />
			{/if}
		</svg>
		<div class="matrix" style:left="{GUTTER}px" style:top="{top}px">
			<div class="headline">Token Attention · {rowName(focus, ctx).replace(/ \(.*/, '')}</div>
			<Heatmap view={matrix} kind="sequential" {domain} width={size.width} height={size.height}
				focus={asKey ? [] : [{ row: token }]} onpick={(q) => ctx.selectToken(q)} {label} {describe} />
			{#if asKey}
				<!-- the selected token's key column -->
				<div class="key-column" style:left="{token * CELL}px" style:width="{CELL}px" style:height="{size.height}px"></div>
				<p class="note" style:top="{size.height + 16}px" style:width="{size.width}px" data-testid="token-matrix-note">
					Only {ctx.tokenName(0).replace(/ \d+$/, '')} 1–{queries} are queries in this layer; {ctx.tokenName(token).replace(/ ·.*/, '')}
					is a key here.
				</p>
			{/if}
		</div>
	</div>
{/if}

<style>
	.flow {
		position: relative;
		background: var(--bg);
		box-shadow: -6px 0 0 var(--bg), 6px 0 0 var(--bg);
	}
	/* the arrows start in the tokens column, the ribbon ends in the next: above both, never in the way */
	.decor {
		position: absolute;
		left: 0;
		top: 0;
		z-index: 1;
		overflow: visible;
		pointer-events: none;
	}
	.under {
		fill: none;
		stroke: var(--bg);
		stroke-width: 4.5px;
		stroke-linecap: round;
	}
	.query-under {
		stroke-width: 6px;
	}
	.keys {
		fill: none;
		stroke: var(--series-1);
		stroke-width: 2px;
	}
	.query {
		fill: none;
		stroke: var(--series-2);
		stroke-width: 2.5px;
	}
	.query-dot {
		fill: var(--series-2);
		stroke: var(--bg);
		stroke-width: 1.5px;
	}
	.head {
		fill: var(--series-1);
	}
	.selected-key {
		fill: none;
		stroke: var(--series-1);
		stroke-width: 2.5px;
		stroke-linejoin: round;
	}
	.key-dot {
		fill: var(--series-1);
		stroke: var(--bg);
		stroke-width: 1.5px;
	}
	.key-head {
		fill: var(--series-1);
	}
	.key-column {
		position: absolute;
		top: 0;
		box-sizing: border-box;
		border: 2px solid var(--series-1);
		border-radius: 2px;
		pointer-events: none;
	}
	.note {
		position: absolute;
		left: 0;
		margin: 0;
		font-size: 10px;
		line-height: 1.3;
		color: var(--muted);
	}
	/* the ribbon's edges carry it over the colored strips of the next column */
	.ribbon {
		stroke: var(--series-1);
		stroke-width: 1.5px;
		stroke-opacity: 0.9;
	}
	.landing-under {
		fill: none;
		stroke: var(--bg);
		stroke-width: 4.5px;
	}
	.landing {
		fill: none;
		stroke: var(--series-1);
		stroke-width: 2px;
	}
	.matrix {
		position: absolute;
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
</style>
