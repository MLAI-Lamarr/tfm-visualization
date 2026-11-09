<script lang="ts">
	// The formula creator's preview: a dataset's first sample as a scatter plot of two features,
	// colored by class (the app's class colors), train rows filled and test rows hollow, with a
	// legend of the class counts. Input data only: no model output. Rows with a missing value in
	// either feature are left out (counted below). Its own tooltip: the page's shared one stays
	// under a modal dialog.
	import type { Dataset } from '#lib/types.ts';
	import { classColor } from '#lib/viz/colors.ts';
	import { theme } from '#lib/viz/theme.svelte.ts';

	let { dataset, x, y }: { dataset: Dataset; x: number; y: number } = $props();

	const W = 380;
	const H = 260;
	const PAD = { left: 44, right: 12, top: 10, bottom: 30 };
	const R = 4;

	const sample = $derived(dataset.samples[0]);
	const trainSize = $derived(dataset.train_size);

	/** an axis's [min, max] over the finite values, widened when they are all equal */
	function extent(c: number): [number, number] {
		const values = sample.rows.map((r) => r[c]).filter(Number.isFinite);
		if (values.length === 0) return [0, 1];
		let lo = Math.min(...values);
		let hi = Math.max(...values);
		if (lo === hi) [lo, hi] = [lo - 1, hi + 1];
		const pad = (hi - lo) * 0.05;
		return [lo - pad, hi + pad];
	}
	const xDomain = $derived(extent(x));
	const yDomain = $derived(extent(y));
	const sx = (v: number) => PAD.left + ((v - xDomain[0]) / (xDomain[1] - xDomain[0])) * (W - PAD.left - PAD.right);
	const sy = (v: number) => H - PAD.bottom - ((v - yDomain[0]) / (yDomain[1] - yDomain[0])) * (H - PAD.top - PAD.bottom);

	const points = $derived(
		sample.rows.flatMap((row, r) =>
			Number.isFinite(row[x]) && Number.isFinite(row[y])
				? [{ r, cx: sx(row[x]), cy: sy(row[y]), label: sample.labels[r], train: r < trainSize }]
				: []
		)
	);
	const missing = $derived(sample.rows.length - points.length);
	const counts = $derived(
		dataset.class_names.map((_, c) => ({
			train: sample.labels.filter((l, r) => l === c && r < trainSize).length,
			test: sample.labels.filter((l, r) => l === c && r >= trainSize).length
		}))
	);

	const fmt = (v: number) => (Math.abs(v) >= 1000 || (v !== 0 && Math.abs(v) < 0.01) ? v.toExponential(1) : +v.toFixed(2));
	let hover = $state<(typeof points)[number] | null>(null);
	/** rows drawn at the hovered spot (integer features stack many rows on one point) */
	const stacked = $derived(hover ? points.filter((p) => p.cx === hover!.cx && p.cy === hover!.cy) : []);
</script>

<figure class="scatter" data-testid="scatter">
	<svg width={W} height={H} role="img" aria-label="Scatter plot of {dataset.feature_names[x]} and {dataset.feature_names[y]} by class">
		<!-- axes: recessive, only their ends labeled -->
		<line class="axis" x1={PAD.left} x2={W - PAD.right} y1={H - PAD.bottom} y2={H - PAD.bottom} />
		<line class="axis" x1={PAD.left} x2={PAD.left} y1={PAD.top} y2={H - PAD.bottom} />
		<text class="tick" x={PAD.left} y={H - PAD.bottom + 14} text-anchor="start">{fmt(xDomain[0])}</text>
		<text class="tick" x={W - PAD.right} y={H - PAD.bottom + 14} text-anchor="end">{fmt(xDomain[1])}</text>
		<text class="tick" x={PAD.left - 6} y={H - PAD.bottom} text-anchor="end">{fmt(yDomain[0])}</text>
		<text class="tick" x={PAD.left - 6} y={PAD.top + 9} text-anchor="end">{fmt(yDomain[1])}</text>
		<text class="name" x={(PAD.left + W - PAD.right) / 2} y={H - 4} text-anchor="middle">{dataset.feature_names[x]}</text>
		<text class="name" transform="translate(12 {(PAD.top + H - PAD.bottom) / 2}) rotate(-90)" text-anchor="middle">
			{dataset.feature_names[y]}
		</text>
		{#each points as p (p.r)}
			{@const color = classColor(p.label, theme.dark)}
			<!-- train: filled, with a 2 px surface ring so overlapping marks stay apart (1 px larger, as
			     the ring covers the edge); test: hollow -->
			<circle cx={p.cx} cy={p.cy} r={p.train ? R + 1 : R} fill={p.train ? color : 'var(--surface-raised)'}
				stroke={p.train ? 'var(--surface-raised)' : color} stroke-width="2" />
		{/each}
		<!-- hit targets larger than the marks -->
		{#each points as p (p.r)}
			<circle cx={p.cx} cy={p.cy} r={R + 4} fill="transparent" role="presentation"
				onpointerenter={() => (hover = p)} onpointerleave={() => (hover = null)} />
		{/each}
		{#if hover}<circle class="ring" cx={hover.cx} cy={hover.cy} r={R + 3} />{/if}
	</svg>
	{#if hover}
		{@const row = sample.rows[hover.r]}
		<div class="tip" style:left="{hover.cx + 10}px" style:top="{hover.cy - 10}px" role="tooltip">
			{#if stacked.length > 1}
				<div class="head">{stacked.length} rows here</div>
				{#each dataset.class_names as name, c}
					{@const n = stacked.filter((p) => p.label === c).length}
					{#if n}<div>{name}: {n}</div>{/if}
				{/each}
			{:else}
				<div class="head">{hover.train ? 'Train' : 'Test'} row {hover.r + 1} · {dataset.class_names[hover.label]}</div>
			{/if}
			<div>{dataset.feature_names[x]} = {fmt(row[x])}</div>
			<div>{dataset.feature_names[y]} = {fmt(row[y])}</div>
		</div>
	{/if}
	<figcaption>
		<ul class="legend" data-testid="class-counts">
			{#each dataset.class_names as name, c}
				<li>
					<span class="swatch" style:background={classColor(c, theme.dark)}></span>{name}
					<span class="muted">{counts[c].train} train · {counts[c].test} test</span>
				</li>
			{/each}
		</ul>
		<div class="muted">
			Sample 1 · ● train ○ test{missing ? ` · ${missing} rows with a missing value not shown` : ''}
		</div>
	</figcaption>
</figure>

<style>
	.scatter {
		position: relative;
		margin: 0;
	}
	.axis {
		stroke: var(--axis);
		stroke-width: 1;
	}
	.tick,
	.name {
		font-size: 11px;
		fill: var(--muted);
	}
	.name {
		fill: var(--text);
	}
	.ring {
		fill: none;
		stroke: var(--text);
		stroke-width: 1.5;
		pointer-events: none;
	}
	.tip {
		position: absolute;
		pointer-events: none;
		background: var(--surface-raised);
		border: 1px solid var(--border);
		border-radius: 6px;
		padding: 4px 8px;
		font-size: 12px;
		font-variant-numeric: tabular-nums;
		white-space: nowrap;
		box-shadow: 0 4px 12px rgb(0 0 0 / 0.12);
	}
	.head {
		font-weight: 600;
	}
	.legend {
		display: flex;
		flex-wrap: wrap;
		gap: 4px 14px;
		margin: 6px 0 2px;
		padding: 0;
		list-style: none;
		font-size: 12px;
	}
	.legend li {
		display: flex;
		align-items: center;
		gap: 5px;
	}
	.swatch {
		width: 10px;
		height: 10px;
		border-radius: 50%;
	}
	.muted {
		color: var(--muted);
		font-size: 12px;
	}
</style>
