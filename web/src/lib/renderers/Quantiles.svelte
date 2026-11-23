<script lang="ts">
	// (rows, batch, quantiles): a predicted distribution per row, drawn on one value axis shared by all
	// rows: the 10–90% interval as a band, ŷ (the mean of the quantiles) as a tick and the true target as
	// a ring. ŷ and the interval are the decoder's own outputs (ctx.summary), never computed here. Train
	// rows get a gray placeholder: their target is part of the input, so the output is no prediction.
	import { blocks, LAYOUT } from '#lib/layout.ts';
	import { at } from '#lib/tensor.ts';
	import { formatTarget, ticks } from '#lib/viz/target.ts';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';
	import { pickRow, rowName, TRAIN_ROW_NOTE, type RendererProps } from './props.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	const FLOW_WIDTH = 96;
	const rows = $derived(tensor.dims[0]);
	const summary = $derived(ctx.summary(stage));
	const last = $derived(tensor.dims[2] - 1);
	/** a row's ŷ and interval: the decoder's outputs, or the quantiles' extremes without them */
	const pred = (r: number) => (summary ? at(summary.pred, r, 0) : NaN);
	const lower = (r: number) => (summary ? at(summary.lower, r, 0) : at(tensor, r, 0, 0));
	const upper = (r: number) => (summary ? at(summary.upper, r, 0) : at(tensor, r, 0, last));
	// the axis: the sample's targets and every test row's interval (display only)
	const domain = $derived.by(() => {
		let [lo, hi] = [ctx.target.lo, ctx.target.hi];
		for (let r = ctx.trainSize; r < rows; r++) {
			const [a, b] = [lower(r), upper(r)];
			if (Number.isFinite(a)) lo = Math.min(lo, a);
			if (Number.isFinite(b)) hi = Math.max(hi, b);
		}
		const pad = (hi - lo) * 0.04 || 0.5;
		return [lo - pad, hi + pad];
	});
	const width = $derived(ctx.large ? 420 : FLOW_WIDTH * ctx.scale);
	const xOf = (v: number) => ((v - domain[0]) / (domain[1] - domain[0])) * (width - 4) + 2;
	const largeRow = $derived(Math.min(14, Math.max(4, 560 / rows)));
	const describe = (r: number) =>
		r < ctx.trainSize
			? [rowName(r, ctx), TRAIN_ROW_NOTE, `y = ${formatTarget(ctx.labels[r])}`]
			: [
					rowName(r, ctx),
					`ŷ = ${formatTarget(pred(r))}`,
					`10–90%: [${formatTarget(lower(r))}, ${formatTarget(upper(r))}]`,
					`true y = ${formatTarget(ctx.labels[r])}`
				];
	const rowList = (from: number, to: number) => Array.from({ length: Math.min(to, rows) - from }, (_, i) => from + i);
</script>

{#snippet line(r: number, height: number)}
	{@const mid = height / 2}
	<svg
		{width}
		{height}
		class="row"
		class:pinned={r === ctx.focus}
		class:hovered={r === ctx.hover && r !== ctx.focus}
		role="button"
		tabindex="-1"
		aria-label={describe(r).join(', ')}
		data-row={r}
		onpointermove={(e) => {
			tooltip.show(e, describe(r));
			ctx.setHover(r);
		}}
		onpointerleave={() => {
			tooltip.hide();
			ctx.setHover(null);
		}}
		onclick={() => pickRow(ctx, stage)(r)}
		onkeydown={() => {}}
	>
		{#if r < ctx.trainSize}
			<rect class="train" x="1" y={height * 0.2} width={width - 2} height={height * 0.6} />
		{:else}
			<line class="track" x1="2" x2={width - 2} y1={mid} y2={mid} />
			<rect class="band" x={xOf(lower(r))} y={height * 0.22} width={Math.max(1, xOf(upper(r)) - xOf(lower(r)))}
				height={height * 0.56} rx="2" />
			{#if summary}
				<line class="pred" x1={xOf(pred(r))} x2={xOf(pred(r))} y1={height * 0.12} y2={height * 0.88} />
			{/if}
			{#if Number.isFinite(ctx.labels[r])}
				<circle class="truth" cx={xOf(ctx.labels[r])} cy={mid} r={Math.min(3.5, height * 0.3)} />
			{/if}
		{/if}
	</svg>
{/snippet}

{#if ctx.large}
	<div class="large">
		{#each rowList(0, rows) as r}
			{#if r === ctx.trainSize}<div class="split"></div>{/if}
			{@render line(r, largeRow)}
		{/each}
		<svg {width} height="18" class="axis" aria-hidden="true">
			{#each ticks(domain[0], domain[1]) as v}
				<line x1={xOf(v)} x2={xOf(v)} y1="0" y2="4" />
				<text x={xOf(v)} y="14">{formatTarget(v)}</text>
			{/each}
		</svg>
		<div class="legend">
			<span class="key band-key"></span> 10–90% interval
			<span class="key pred-key"></span> ŷ (mean of the quantiles)
			<span class="key truth-key"></span> true y
		</div>
	</div>
{:else}
	<div class="flow" style:width="{width}px">
		{#each blocks(ctx.lines) as b}
			{#if b.kind === 'space'}
				<div style:height="{b.height}px"></div>
			{:else}
				{#each rowList(b.from, b.to) as r}{@render line(r, LAYOUT.row)}{/each}
			{/if}
		{/each}
	</div>
{/if}

<style>
	.flow,
	.large {
		display: flex;
		flex-direction: column;
	}
	.row {
		display: block;
		cursor: pointer;
		outline: none;
	}
	.row.pinned {
		outline: 1px solid var(--text);
	}
	.row.hovered {
		outline: 1px dashed var(--muted);
	}
	.train {
		fill: var(--band-hover);
		stroke: var(--axis);
		stroke-dasharray: 2 2;
	}
	.track {
		stroke: var(--axis);
		stroke-width: 1px;
	}
	.band {
		fill: var(--series-1);
		opacity: 0.35;
	}
	.pred {
		stroke: var(--text);
		stroke-width: 2px;
	}
	.truth {
		fill: none;
		stroke: var(--text);
		stroke-width: 1.5px;
	}
	.split {
		border-top: 1px solid var(--text);
	}
	.axis line {
		stroke: var(--axis);
	}
	.axis text {
		font-size: 9px;
		fill: var(--muted);
		text-anchor: middle;
	}
	.legend {
		display: flex;
		align-items: center;
		gap: 6px;
		font-size: 11px;
		color: var(--muted);
		margin-top: 4px;
	}
	.key {
		display: inline-block;
		width: 12px;
		height: 8px;
		margin-left: 6px;
	}
	.band-key {
		background: var(--series-1);
		opacity: 0.35;
	}
	.pred-key {
		width: 3px;
		height: 12px;
		background: var(--text);
	}
	.truth-key {
		width: 7px;
		height: 7px;
		border: 1.5px solid var(--text);
		border-radius: 50%;
	}
</style>
