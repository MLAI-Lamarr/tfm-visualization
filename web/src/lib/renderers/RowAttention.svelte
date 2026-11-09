<script lang="ts">
	// Attention whose rows line up with the table but whose keys are not rows: one strip per row over
	// the keys, for the selected head (and cell or token). Three kinds:
	//   token_attention      the selected token's attention over the tokens of its own row
	//   row_point_attention  each row's attention over a cell's inducing points
	//   point_row_attention  the inducing points' attention over the train rows, turned around: per
	//                        row, how much each point attends to it (test rows are no keys: empty)
	// Enlarged: the rows × keys matrix, the pinned row's bars and, for tokens, the pinned row's whole
	// token × token matrix.
	import { nr } from '#lib/numbering.ts';
	import ColorLegend from '#lib/viz/ColorLegend.svelte';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import RowStrips from '#lib/viz/RowStrips.svelte';
	import AttentionBars from './AttentionBars.svelte';
	import { focusMarks, heatmapSize, rowName, stripProps, stripWidth, type RendererProps } from './props.ts';
	import Unavailable from './Unavailable.svelte';
	import { rowView, tokenMatrix } from './views.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	// numbers: an equal selection after a context rebuild (hover) keeps the view, so nothing is redrawn
	const head = $derived(ctx.head);
	const cell = $derived(ctx.cell);
	const token = $derived(ctx.token);
	const view = $derived(rowView(stage.kind, tensor, { head, cell, token }));
	const domain = $derived(view ? robustMax(view) : 1);
	const tokens = $derived(stage.kind === 'token_attention');

	const keyName = (c: number) => (tokens ? ctx.tokenName(c) : `inducing point ${nr(c)}`);
	const what = $derived(
		tokens
			? `${ctx.tokenName(token)} attending to the tokens of its row`
			: stage.kind === 'row_point_attention'
				? `each row attending to the inducing points of ${ctx.cellName(cell)}`
				: `the inducing points of ${ctx.cellName(cell)} attending to each train row`
	);
	const describe = (r: number, c: number, v: number) =>
		stage.kind === 'point_row_attention'
			? [rowName(r, ctx), `inducing point ${nr(c)} → this row: ${formatValue(v)}`]
			: [rowName(r, ctx), `${keyName(c)}: ${formatValue(v)}`];
	const label = $derived(view ? `${stage.title}, head ${nr(head)}: ${what}, ${view.rows} rows × ${view.cols} keys` : stage.title);
	const pinned = $derived(tokens ? tokenMatrix(tensor, ctx.focus, head) : null);
	const pinnedDomain = $derived(pinned ? robustMax(pinned) : 1);
</script>

{#if !view}
	<Unavailable {stage} {ctx} />
{:else if ctx.large}
	<p class="what">{what[0].toUpperCase() + what.slice(1)} (head {nr(head)}).</p>
	<Heatmap {view} kind="sequential" {domain} {...heatmapSize(view.rows, view.cols, ctx.scale)} splitRow={ctx.trainSize}
		focus={focusMarks(ctx)} onpick={ctx.pick} {label} {describe} />
	<ColorLegend kind="sequential" {domain} />
	{#if stage.kind !== 'point_row_attention'}
		<div class="bars">
			<AttentionBars {view} row={ctx.focus} {ctx} title={stage.title} keys={view.cols} {keyName}
				over={tokens ? 'the tokens of its row' : 'the inducing points'} />
		</div>
	{/if}
	{#if pinned}
		<figure class="tokens">
			<figcaption>{rowName(ctx.focus, ctx)}: every query token (rows) over every token (columns), head {nr(head)}</figcaption>
			<Heatmap view={pinned} kind="sequential" domain={pinnedDomain} width={Math.max(160, pinned.cols * 18)}
				height={Math.max(60, pinned.rows * 18)} label="Token attention of {rowName(ctx.focus, ctx)}"
				describe={(q, k, v) => [`${ctx.tokenName(q)} → ${ctx.tokenName(k)}`, formatValue(v)]} />
		</figure>
	{/if}
{:else}
	<RowStrips {view} kind="sequential" {domain} width={stripWidth(view.cols, ctx)} {describe} {label} {...stripProps(ctx, stage)} />
{/if}

<style>
	.what {
		margin: 0 0 8px;
		font-size: 13px;
		color: var(--muted);
	}
	.bars,
	.tokens {
		margin: 12px 0 0;
		max-width: 880px;
	}
	figcaption {
		font-size: 12px;
		color: var(--muted);
		margin-bottom: 4px;
	}
</style>
