<script lang="ts">
	// How a regression decoder (a layer's logit lens or the final decoder) turns one row's vector into a
	// prediction: the vector → the decoder (named, its weights are no graph output) → sorted quantiles
	// in target units → the predicted distribution (its quantile function, with the 10–90% interval,
	// ŷ = the mean of the quantiles and the true target) → the prediction. Below, the same row read by
	// every layer's decoder, with each one's test R² (RMSE in the tooltip); click a layer to show its
	// decoder. Every number is a graph output; the quantile levels i / (Q + 1) are the axis.
	import type { Snippet } from 'svelte';
	import { TRAIN_ROW_NOTE } from '#lib/renderers/props.ts';
	import type { Readout, RegressionColumn, RowTarget } from '#lib/rowview.ts';
	import { theme } from '#lib/viz/theme.svelte.ts';
	import { formatR2, formatTarget, ticks, type TargetScale } from '#lib/viz/target.ts';
	import Tex from '#lib/viz/Tex.svelte';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';
	import { nr } from '#lib/numbering.ts';

	let {
		readout,
		row,
		train,
		label,
		scale,
		dims,
		input,
		show
	}: {
		readout: Readout;
		row: number;
		train: boolean;
		/** the row's true target */
		label: number;
		scale: TargetScale;
		/** values per row the decoder reads */
		dims: number;
		/** the decoder's input column (rendered by the dialog) */
		input: Snippet<[number]>;
		/** switch the dialog to another decoder */
		show: (target: RowTarget) => void;
	} = $props();

	const INPUT_H = 200;
	const columns = $derived(readout.columns as RegressionColumn[]);
	const column = $derived(columns[readout.current]);
	const count = $derived(columns.length);

	// --- the predicted distribution: quantile function, x = value, y = level ---
	const DW = 300;
	const DH = 170;
	const DL = 34;
	const DB = 22;
	const levels = $derived(column.quantiles.cols);
	const qs = $derived(Array.from({ length: levels }, (_, i) => column.quantiles.get(row, i)));
	const dDomain = $derived.by(() => {
		const values = [...qs, label].filter((v) => Number.isFinite(v));
		const lo = Math.min(...values);
		const hi = Math.max(...values);
		const pad = (hi - lo) * 0.05 || 0.5;
		return [lo - pad, hi + pad];
	});
	const dx = (v: number) => DL + ((v - dDomain[0]) / (dDomain[1] - dDomain[0])) * (DW - DL - 8);
	const dy = (p: number) => 6 + (1 - p) * (DH - DB - 6);
	const curve = $derived(qs.map((q, i) => `${dx(q)},${dy((i + 1) / (levels + 1))}`).join(' '));
	const pred = $derived(column.pred(row));
	const lower = $derived(column.lower(row));
	const upper = $derived(column.upper(row));
	const median = $derived(column.median?.(row));
	const inside = $derived(label >= lower && label <= upper);

	// --- the trajectory: one column per decoder, the final decoder set apart ---
	const COL_W = 40;
	const FINAL_GAP = 14;
	const LEFT = 48;
	const RIGHT = 70;
	const TOP = 10;
	const PLOT_H = 150;
	const AXIS_H = 18;
	const R2_H = 30;
	const xOf = (i: number) => LEFT + i * COL_W + (i === count - 1 ? FINAL_GAP : 0) + COL_W / 2;
	const tDomain = $derived.by(() => {
		const values = [label, ...columns.flatMap((c) => [c.lower(row), c.upper(row), c.pred(row)])].filter((v) =>
			Number.isFinite(v)
		);
		const lo = Math.min(...values);
		const hi = Math.max(...values);
		const pad = (hi - lo) * 0.06 || 0.5;
		return [lo - pad, hi + pad];
	});
	const yOf = (v: number) => TOP + (1 - (v - tDomain[0]) / (tDomain[1] - tDomain[0])) * PLOT_H;
	const width = $derived(xOf(count - 1) + COL_W / 2 + RIGHT);
	const r2Top = TOP + PLOT_H + AXIS_H + 8;
	const height = r2Top + R2_H + 14;
	const line = $derived(columns.slice(0, -1).map((c, i) => `${xOf(i)},${yOf(c.pred(row))}`).join(' '));
	const r2Height = (r2: number) => (Number.isNaN(r2) ? 0 : Math.max(0, Math.min(1, r2)) * R2_H);
	let hovered = $state<number | null>(null);

	function describe(c: RegressionColumn) {
		return [
			`${c.name} (reads ${c.reads})`,
			`ŷ = ${formatTarget(c.pred(row))}`,
			`10–90%: [${formatTarget(c.lower(row))}, ${formatTarget(c.upper(row))}]`,
			`test R² ${formatR2(c.r2)} · RMSE ${formatTarget(c.rmse)}`
		];
	}
</script>

<div class="readout" data-testid="readout">
	<div class="pipeline">
		<div class="step">{@render input(INPUT_H)}</div>
		<div class="arrow" aria-hidden="true">→</div>
		<div class="box" data-testid="decoder">
			<div class="box-title">{column.name}</div>
			<p>
				A small neural network that reads {column.reads} ({dims} values) and gives {levels} quantiles of the
				standardized target. Its weights are not shown.
			</p>
		</div>
		<div class="arrow" aria-hidden="true">→</div>
		<div class="box">
			<div class="box-title">Sort &amp; unscale</div>
			<div class="formula"><Tex tex={readout.formula} /></div>
			<p>sorts the quantiles and maps them back to the target's units with the train rows' μ and σ.</p>
		</div>
		<div class="arrow" aria-hidden="true">→</div>
		<div class="box dist" data-testid="distribution">
			<div class="box-title">Predicted distribution</div>
			<svg width={DW} height={DH} role="img" aria-label="Quantile function of row {nr(row)}">
				<rect class="band" x={dx(lower)} y={dy(1)} width={Math.max(1, dx(upper) - dx(lower))} height={dy(0) - dy(1)} />
				{#each [0, 0.5, 1] as p}
					<line class="grid" x1={DL} x2={DW - 8} y1={dy(p)} y2={dy(p)} />
					<text class="tick" x={DL - 4} y={dy(p) + 3} text-anchor="end">{Math.round(100 * p)}%</text>
				{/each}
				{#each ticks(dDomain[0], dDomain[1]) as v}
					<text class="tick" x={dx(v)} y={DH - 6} text-anchor="middle">{formatTarget(v)}</text>
				{/each}
				<polyline class="curve" points={curve} />
				{#if median !== undefined}
					<circle class="median" cx={dx(median)} cy={dy(0.5)} r="3" />
				{/if}
				<line class="pred" x1={dx(pred)} x2={dx(pred)} y1={dy(1)} y2={dy(0)} />
				{#if Number.isFinite(label)}
					<line class="truth" x1={dx(label)} x2={dx(label)} y1={dy(1)} y2={dy(0)} />
				{/if}
			</svg>
			<div class="legend">
				<span class="key band-key"></span>10–90%
				<span class="key pred-key"></span>ŷ
				{#if median !== undefined}<span class="key median-key"></span>median{/if}
				<span class="key truth-key"></span>{train ? 'label' : 'true y'}
			</div>
		</div>
		<div class="arrow" aria-hidden="true">→</div>
		<div class="box verdict" data-testid="verdict">
			{#if train}
				<div class="box-title">No prediction</div>
				<p>{TRAIN_ROW_NOTE}.</p>
				<p class="value">label: {formatTarget(label)}</p>
			{:else}
				<div class="box-title">Prediction</div>
				<p class="value big">
					<span class="swatch" style:background={scale.color(pred, theme.dark)}></span>ŷ = <b>{formatTarget(pred)}</b>
				</p>
				<p class="muted-text">the mean of the quantiles</p>
				<p class="value">10–90%: [{formatTarget(lower)}, {formatTarget(upper)}]</p>
				{#if median !== undefined}<p class="value">median: {formatTarget(median)}</p>{/if}
				<p class="value">
					<span class="swatch" style:background={scale.color(label, theme.dark)}></span>true y = {formatTarget(label)}
				</p>
				<p class="result" class:right={inside}>{inside ? '✓ inside the 10–90% interval' : '✗ outside the 10–90% interval'}</p>
			{/if}
		</div>
	</div>

	<h3>The same row, read by every layer's {readout.noun}</h3>
	<p class="note">
		{#if train}
			{TRAIN_ROW_NOTE}: these values show what the decoders read from it, not predictions.
		{:else}
			Where ŷ settles near the true value and the band narrows, the layers have worked out the target. Click a layer
			to show its decoder above.
		{/if}
	</p>
	<svg {width} {height} class="trajectory" role="img" aria-label="Predictions of row {nr(row)} per layer"
		data-testid="trajectory">
		<rect class="current" x={xOf(readout.current) - COL_W / 2 + 2} y={TOP - 6} width={COL_W - 4}
			height={r2Top + R2_H - TOP + 8} rx="4" />
		{#each ticks(tDomain[0], tDomain[1]) as v}
			<line class="grid" x1={LEFT} x2={xOf(count - 1) + COL_W / 2} y1={yOf(v)} y2={yOf(v)} />
			<text class="tick" x={LEFT - 6} y={yOf(v) + 3} text-anchor="end">{formatTarget(v)}</text>
		{/each}
		{#each columns as c, i}
			<text class="axis" class:on={i === readout.current} x={xOf(i)} y={TOP + PLOT_H + 14}>{c.short}</text>
			<rect class="band" x={xOf(i) - 6} y={yOf(c.upper(row))} width="12"
				height={Math.max(1, yOf(c.lower(row)) - yOf(c.upper(row)))} rx="2" />
		{/each}
		{#if Number.isFinite(label)}
			<line class="truth" x1={LEFT} x2={xOf(count - 1) + COL_W / 2} y1={yOf(label)} y2={yOf(label)} />
			<text class="direct" x={xOf(count - 1) + COL_W / 2 + 6} y={yOf(label) + 3}>{train ? 'label' : 'true y'}</text>
		{/if}
		<polyline class="line" points={line} />
		{#each columns as c, i}
			<circle class="marker" cx={xOf(i)} cy={yOf(c.pred(row))} r="4" style:fill={scale.color(c.pred(row), theme.dark)} />
		{/each}
		<text class="tick" x={LEFT - 6} y={r2Top + R2_H - 2} text-anchor="end">R²</text>
		{#each columns as c, i}
			{@const h = r2Height(c.r2)}
			<rect class="r2" x={xOf(i) - 8} y={r2Top + R2_H - h} width="16" height={Math.max(h, 1)} rx="2" />
			{#if i === readout.current || i === hovered}
				<text class="r2-value" x={xOf(i)} y={r2Top + R2_H + 11}>{formatR2(c.r2)}</text>
			{/if}
		{/each}
		{#each columns as c, i}
			<rect
				class="hit"
				x={xOf(i) - COL_W / 2}
				y={0}
				width={COL_W}
				{height}
				role="presentation"
				onpointermove={(e) => {
					hovered = i;
					tooltip.show(e, describe(c));
				}}
				onpointerleave={() => {
					hovered = null;
					tooltip.hide();
				}}
				onclick={() => i !== readout.current && show(c.target)}
			/>
		{/each}
	</svg>
	<div class="note">Band: 10–90% interval; dot: ŷ; bars: test R² (below 0 drawn empty).</div>
</div>

<style>
	.readout {
		display: flex;
		flex-direction: column;
		gap: 6px;
	}
	.pipeline {
		display: flex;
		align-items: center;
		gap: 10px;
		overflow-x: auto;
		padding-bottom: 4px;
	}
	.step {
		display: flex;
		flex-direction: column;
		gap: 6px;
		width: min-content;
		min-width: 112px;
		flex: none;
	}
	.arrow {
		color: var(--muted);
		font-size: 18px;
		flex: none;
	}
	.box {
		flex: none;
		width: 170px;
		border: 1px solid var(--border);
		border-radius: 8px;
		background: var(--surface);
		padding: 8px 10px;
		font-size: 12px;
	}
	.box.dist {
		width: auto;
	}
	.box p {
		margin: 4px 0 0;
		color: var(--muted);
		line-height: 1.35;
	}
	.box-title {
		font-weight: 600;
		font-size: 13px;
		margin-bottom: 2px;
	}
	.formula {
		font: 11px var(--mono);
		color: var(--text);
		white-space: nowrap;
	}
	.verdict .value {
		display: flex;
		align-items: center;
		gap: 6px;
		color: var(--text);
		font-variant-numeric: tabular-nums;
	}
	.verdict .big {
		font-size: 14px;
	}
	.verdict .muted-text {
		margin-top: 0;
		font-size: 11px;
	}
	.swatch {
		width: 10px;
		height: 10px;
		border-radius: 2px;
		flex: none;
	}
	.result {
		font-weight: 600;
		color: var(--danger) !important;
	}
	.result.right {
		color: var(--good) !important;
	}
	h3 {
		margin: 10px 0 0;
		font-size: 13px;
	}
	.note {
		margin: 0;
		font-size: 12px;
		color: var(--muted);
	}
	svg {
		display: block;
		overflow: visible;
	}
	.band {
		fill: var(--series-1);
		opacity: 0.25;
	}
	.grid {
		stroke: var(--border);
		stroke-width: 1px;
	}
	.tick,
	.axis,
	.direct,
	.r2-value {
		font-size: 10px;
		fill: var(--muted);
	}
	.axis,
	.r2-value {
		text-anchor: middle;
	}
	.axis.on {
		fill: var(--text);
		font-weight: 600;
	}
	.curve,
	.line {
		fill: none;
		stroke: var(--series-1);
		stroke-width: 2px;
	}
	.pred {
		stroke: var(--text);
		stroke-width: 2px;
	}
	.truth {
		stroke: var(--text);
		stroke-width: 1.5px;
		stroke-dasharray: 4 3;
	}
	.median {
		fill: var(--surface);
		stroke: var(--text);
		stroke-width: 1.5px;
	}
	.marker {
		stroke: var(--surface);
		stroke-width: 1.5px;
	}
	.r2 {
		fill: var(--series-1);
	}
	.current {
		fill: var(--band-hover);
	}
	.hit {
		fill: transparent;
		cursor: pointer;
	}
	.legend {
		display: flex;
		align-items: center;
		gap: 4px;
		font-size: 11px;
		color: var(--muted);
	}
	.key {
		display: inline-block;
		width: 12px;
		height: 8px;
		margin-left: 6px;
	}
	.band-key {
		background: var(--series-1);
		opacity: 0.25;
	}
	.pred-key {
		width: 3px;
		height: 12px;
		background: var(--text);
	}
	.median-key {
		width: 7px;
		height: 7px;
		border: 1.5px solid var(--text);
		border-radius: 50%;
	}
	.truth-key {
		width: 12px;
		height: 0;
		border-top: 1.5px dashed var(--text);
	}
</style>
