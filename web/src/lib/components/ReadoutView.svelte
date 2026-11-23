<script lang="ts">
	// How a decoder (a layer's logit-lens probe or the final decoder) turns one row's vector into a
	// prediction: the vector → the decoder (a small network, named, its weights are no graph output)
	// → softmax → one probability per class → the predicted class, against the true label. Below,
	// the same row read by every decoder, layer by layer (the logit lens), with each one's test
	// accuracy; click a layer to show its decoder. Every number is a graph output; only the probes'
	// predicted class is the largest probability picked here (display only, the structure names no
	// probe prediction).
	import Tex from '#lib/viz/Tex.svelte';
	import type { Snippet } from 'svelte';
	import { nr } from '#lib/numbering.ts';
	import { TRAIN_ROW_NOTE } from '#lib/renderers/props.ts';
	import type { ClassColumn, Readout, RowTarget } from '#lib/rowview.ts';
	import ClassLegend from '#lib/viz/ClassLegend.svelte';
	import { classColor } from '#lib/viz/colors.ts';
	import { theme } from '#lib/viz/theme.svelte.ts';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';

	let {
		readout,
		row,
		train,
		label,
		classNames,
		dims,
		input,
		show
	}: {
		readout: Readout;
		row: number;
		train: boolean;
		/** the row's true class */
		label: number;
		classNames: string[];
		/** values per row the decoder reads */
		dims: number;
		/** the decoder's input column (rendered by the dialog) */
		input: Snippet<[number]>;
		/** switch the dialog to another decoder */
		show: (target: RowTarget) => void;
	} = $props();

	/** height of the input column in the pipeline */
	const INPUT_H = 200;
	// the trajectory: one column per decoder, the final decoder set apart like in the logit lens
	const COL_W = 40;
	const FINAL_GAP = 14;
	const LEFT = 40;
	const RIGHT = 96;
	const TOP = 10;
	const PLOT_H = 150;
	const AXIS_H = 18;
	const ACC_H = 30;
	const LABEL_GAP = 12;

	const percent = (p: number) => `${(100 * p).toFixed(1)}%`;
	const short = (p: number) => (Number.isNaN(p) ? '–' : `${Math.round(100 * p)}%`);
	/** a classification readout: RowDialog shows RegressionReadout otherwise */
	const columns = $derived(readout.columns as ClassColumn[]);
	const column = $derived(columns[readout.current]);
	const probs = (c: ClassColumn) => classNames.map((_, k) => c.probs.get(row, k));
	/** the predicted class: the graph's prediction where the structure names it, else the largest probability (display only) */
	function predicted(c: ClassColumn) {
		if (c.pred) return c.pred(row);
		const p = probs(c);
		return p.indexOf(Math.max(...p));
	}
	const current = $derived(probs(column));
	const prediction = $derived(predicted(column));

	const count = $derived(columns.length);
	const xOf = (i: number) => LEFT + i * COL_W + (i === count - 1 ? FINAL_GAP : 0) + COL_W / 2;
	const yOf = (p: number) => TOP + (1 - p) * PLOT_H;
	const width = $derived(xOf(count - 1) + COL_W / 2 + RIGHT);
	const accTop = TOP + PLOT_H + AXIS_H + 8;
	const height = accTop + ACC_H + 14;
	/** the probes form one line per class; the final decoder is a separate model: markers only */
	const probes = $derived(columns.slice(0, -1));
	const lines = $derived(
		classNames.map((_, k) => probes.map((c, i) => `${xOf(i)},${yOf(c.probs.get(row, k))}`).join(' '))
	);
	/** direct labels right of the final decoder, nudged apart so they never overlap */
	const labels = $derived.by(() => {
		const last = columns[count - 1];
		const placed = classNames
			.map((name, k) => ({ name, k, y: yOf(last.probs.get(row, k)) }))
			.sort((a, b) => a.y - b.y);
		for (let i = 1; i < placed.length; i++) placed[i].y = Math.max(placed[i].y, placed[i - 1].y + LABEL_GAP);
		return placed;
	});
	let hovered = $state<number | null>(null);

	function describe(c: ClassColumn) {
		return [
			`${c.name} (reads ${c.reads})`,
			...classNames.map((name, k) => `${name}: ${percent(c.probs.get(row, k))}`),
			`test accuracy: ${short(c.accuracy)}`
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
				A small neural network that reads {column.reads} ({dims} values) and gives one score per class. It was
				trained to predict the class from exactly this vector; its weights are not shown.
			</p>
		</div>
		<div class="arrow" aria-hidden="true">→</div>
		<div class="box">
			<div class="box-title">Softmax</div>
			<div class="formula"><Tex tex={readout.formula} /></div>
			<p>turns the scores into probabilities that add up to 100%.</p>
		</div>
		<div class="arrow" aria-hidden="true">→</div>
		<div class="bars" class:muted={train} data-testid="class-bars">
			<div class="box-title">Probabilities</div>
			{#each classNames as name, k}
				<div class="bar-row" class:predicted={!train && k === prediction}>
					<span class="name">{name}</span>
					<span class="track">
						<span class="fill" style:width="{100 * current[k]}%" style:background={classColor(k, theme.dark)}></span>
					</span>
					<span class="pct">{percent(current[k])}</span>
				</div>
			{/each}
		</div>
		<div class="arrow" aria-hidden="true">→</div>
		<div class="box verdict" data-testid="verdict">
			{#if train}
				<div class="box-title">No prediction</div>
				<p>{TRAIN_ROW_NOTE}.</p>
				<p class="class"><span class="swatch" style:background={classColor(label, theme.dark)}></span>label: {classNames[label]}</p>
			{:else}
				<div class="box-title">Prediction</div>
				<p class="class">
					<span class="swatch" style:background={classColor(prediction, theme.dark)}></span><b>{classNames[prediction]}</b>
				</p>
				<p class="muted-text">the class with the highest probability</p>
				<p class="class">
					<span class="swatch" style:background={classColor(label, theme.dark)}></span>true class: {classNames[label]}
				</p>
				<p class="result" class:right={prediction === label}>
					{prediction === label ? '✓ correct' : '✗ wrong'}
				</p>
			{/if}
		</div>
	</div>

	<h3>The same row, read by every layer's {readout.noun}</h3>
	<p class="note">
		{#if train}
			{TRAIN_ROW_NOTE}: these curves show what the decoders read from it, not predictions.
		{:else}
			Where the curves separate, the layers have worked out the class. Click a layer to show its decoder above.
		{/if}
	</p>
	<svg {width} {height} class="trajectory" role="img" aria-label="Class probabilities of row {nr(row)} per layer"
		data-testid="trajectory">
		<!-- shown and hovered decoders -->
		<rect class="current" x={xOf(readout.current) - COL_W / 2 + 2} y={TOP - 6} width={COL_W - 4}
			height={accTop + ACC_H - TOP + 8} rx="4" />
		{#if hovered !== null && hovered !== readout.current}
			<line class="crosshair" x1={xOf(hovered)} x2={xOf(hovered)} y1={TOP} y2={TOP + PLOT_H} />
		{/if}
		<!-- axes: 0 / 50 / 100 % -->
		{#each [0, 0.5, 1] as p}
			<line class="grid" x1={LEFT} x2={xOf(count - 1) + COL_W / 2} y1={yOf(p)} y2={yOf(p)} />
			<text class="tick" x={LEFT - 6} y={yOf(p) + 3}>{Math.round(100 * p)}%</text>
		{/each}
		{#each columns as c, i}
			<text class="axis" class:on={i === readout.current} x={xOf(i)} y={TOP + PLOT_H + 14}>{c.short}</text>
		{/each}
		<!-- one line per class over the probes, markers for every decoder -->
		{#each classNames as _, k}
			<polyline class="line" points={lines[k]} style:stroke={classColor(k, theme.dark)} />
		{/each}
		{#each columns as c, i}
			{#each classNames as _, k}
				<circle class="marker" cx={xOf(i)} cy={yOf(c.probs.get(row, k))} r="4" style:fill={classColor(k, theme.dark)} />
			{/each}
		{/each}
		<!-- direct labels next to the final decoder -->
		{#each labels as l (l.k)}
			<text class="direct" x={xOf(count - 1) + COL_W / 2 + 8} y={l.y + 3}>{l.name}</text>
		{/each}
		<!-- test accuracy per decoder -->
		<text class="tick" x={LEFT - 6} y={accTop + ACC_H - 2}>acc.</text>
		{#each columns as c, i}
			{@const h = Number.isNaN(c.accuracy) ? 0 : c.accuracy * ACC_H}
			<rect class="accuracy" x={xOf(i) - 8} y={accTop + ACC_H - h} width="16" height={Math.max(h, 1)} rx="2" />
			{#if i === readout.current || i === hovered}
				<text class="acc-value" x={xOf(i)} y={accTop + ACC_H + 11}>{short(c.accuracy)}</text>
			{/if}
		{/each}
		<!-- hit targets: a whole column per decoder -->
		{#each columns as c, i}
			<rect
				class="hit"
				x={xOf(i) - COL_W / 2}
				y={0}
				width={COL_W}
				height={height}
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
	<ClassLegend names={classNames} />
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
		/* at least 112 px; wider when its formula (on one line) needs it */
		width: min-content;
		min-width: 112px;
		flex: none;
	}
	.arrow {
		color: var(--muted);
		font-size: 18px;
		flex: none;
	}
	.box,
	.bars {
		flex: none;
		border: 1px solid var(--border);
		border-radius: 8px;
		background: var(--surface);
		padding: 8px 10px;
		font-size: 12px;
	}
	.box {
		width: 170px;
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
	.bars {
		width: 250px;
		display: grid;
		gap: 4px;
	}
	.bars.muted .track {
		opacity: 0.5;
	}
	.bar-row {
		display: grid;
		grid-template-columns: 76px 1fr 44px;
		align-items: center;
		gap: 6px;
	}
	.name {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.predicted .name,
	.predicted .pct {
		font-weight: 700;
	}
	.track {
		height: 10px;
		border-radius: 0 4px 4px 0;
		background: var(--band);
		overflow: hidden;
	}
	.fill {
		display: block;
		height: 100%;
		border-radius: 0 4px 4px 0;
	}
	.pct {
		text-align: right;
		font-variant-numeric: tabular-nums;
	}
	.verdict .class {
		display: flex;
		align-items: center;
		gap: 6px;
		color: var(--text);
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
		margin: 12px 0 0;
		font-size: 11px;
		font-weight: 600;
		text-transform: uppercase;
		letter-spacing: 0.04em;
		color: var(--muted);
		border-bottom: 1px solid var(--border);
	}
	.note {
		margin: 0;
		font-size: 12px;
		color: var(--muted);
	}
	.trajectory {
		display: block;
		overflow: visible;
	}
	.current {
		fill: var(--band-pin);
	}
	.grid {
		stroke: var(--border);
		stroke-width: 1px;
	}
	.crosshair {
		stroke: var(--axis);
		stroke-width: 1px;
		stroke-dasharray: 2 2;
	}
	.tick,
	.axis,
	.acc-value {
		font-size: 10px;
		fill: var(--muted);
		font-variant-numeric: tabular-nums;
	}
	.tick {
		text-anchor: end;
	}
	.axis,
	.acc-value {
		text-anchor: middle;
	}
	.axis.on {
		fill: var(--text);
		font-weight: 600;
	}
	.line {
		fill: none;
		stroke-width: 2px;
		stroke-linejoin: round;
	}
	.marker {
		stroke: var(--surface-raised);
		stroke-width: 2px;
	}
	.direct {
		font-size: 11px;
		fill: var(--text);
	}
	.accuracy {
		fill: var(--muted);
		opacity: 0.6;
	}
	.hit {
		fill: transparent;
		cursor: pointer;
	}
</style>
