<script lang="ts" module>
	/** the plot area inside the axes, in px from the figure's top left */
	export interface PlotArea {
		left: number;
		top: number;
		width: number;
		height: number;
	}
	/** the plot's scales, for marks drawn under the points (a curve) */
	export interface PlotScales {
		sx: (v: number) => number;
		sy: (v: number) => number;
	}
</script>

<script lang="ts">
	// Rows as a scatter plot of two features, colored by class (the app's class colors), train rows
	// filled and test rows hollow. Rows with a missing value in either feature are left out. Optional:
	// fixed axis domains, a background drawn under the plot area (the decision regions), test rows
	// marked as misclassified, a pinned row, a click handler and extra tooltip lines; a color and a name
	// per row instead of the class's (regression targets), and marks under the points. Its own tooltip:
	// the page's shared one stays under a modal dialog.
	import type { Snippet } from 'svelte';
	import { extent } from '#lib/regions.ts';
	import { classColor } from './colors.ts';
	import { theme } from './theme.svelte.ts';

	let {
		rows,
		labels,
		trainSize,
		x,
		y,
		featureNames,
		classNames,
		width = 380,
		height = 260,
		xDomain: xFixed,
		yDomain: yFixed,
		wrong,
		pinned = null,
		onpick,
		details,
		background,
		color: colorOf,
		name: nameOf,
		marks
	}: {
		rows: number[][];
		labels: number[];
		trainSize: number;
		x: number;
		y: number;
		featureNames: string[];
		classNames: string[];
		width?: number;
		height?: number;
		xDomain?: [number, number];
		yDomain?: [number, number];
		/** test rows to mark as misclassified */
		wrong?: (row: number) => boolean;
		pinned?: number | null;
		onpick?: (row: number) => void;
		/** tooltip lines after the row's values */
		details?: (row: number) => string[];
		background?: Snippet<[PlotArea]>;
		/** a row's color and name instead of its class's (e.g. a regression target) */
		color?: (row: number) => string;
		name?: (row: number) => string;
		/** marks drawn over the axes, under the points */
		marks?: Snippet<[PlotScales]>;
	} = $props();

	const PAD = { left: 44, right: 12, top: 10, bottom: 30 };
	const R = 4;

	const xDomain = $derived(xFixed ?? extent(rows.map((r) => r[x]), 0.05));
	const yDomain = $derived(yFixed ?? extent(rows.map((r) => r[y]), 0.05));
	const area = $derived<PlotArea>({
		left: PAD.left,
		top: PAD.top,
		width: width - PAD.left - PAD.right,
		height: height - PAD.top - PAD.bottom
	});
	const sx = (v: number) => area.left + ((v - xDomain[0]) / (xDomain[1] - xDomain[0])) * area.width;
	const sy = (v: number) => area.top + area.height - ((v - yDomain[0]) / (yDomain[1] - yDomain[0])) * area.height;

	const points = $derived(
		rows.flatMap((row, r) =>
			Number.isFinite(row[x]) && Number.isFinite(row[y])
				? [{ r, cx: sx(row[x]), cy: sy(row[y]), label: labels[r], train: r < trainSize }]
				: []
		)
	);
	const pin = $derived(points.find((p) => p.r === pinned));

	const fmt = (v: number) => (Math.abs(v) >= 1000 || (v !== 0 && Math.abs(v) < 0.01) ? v.toExponential(1) : +v.toFixed(2));
	let hover = $state<(typeof points)[number] | null>(null);
	/** rows drawn at the hovered spot (integer features stack many rows on one point) */
	const stacked = $derived(hover ? points.filter((p) => p.cx === hover!.cx && p.cy === hover!.cy) : []);
</script>

<div class="scatter" style:width="{width}px" style:height="{height}px">
	{@render background?.(area)}
	<svg {width} {height} role="img" aria-label="Scatter plot of {featureNames[x]} and {featureNames[y]}">
		<!-- axes: recessive, only their ends labeled -->
		<line class="axis" x1={area.left} x2={area.left + area.width} y1={area.top + area.height} y2={area.top + area.height} />
		<line class="axis" x1={area.left} x2={area.left} y1={area.top} y2={area.top + area.height} />
		<text class="tick" x={area.left} y={area.top + area.height + 14} text-anchor="start">{fmt(xDomain[0])}</text>
		<text class="tick" x={area.left + area.width} y={area.top + area.height + 14} text-anchor="end">{fmt(xDomain[1])}</text>
		<text class="tick" x={area.left - 6} y={area.top + area.height} text-anchor="end">{fmt(yDomain[0])}</text>
		<text class="tick" x={area.left - 6} y={area.top + 9} text-anchor="end">{fmt(yDomain[1])}</text>
		<text class="name" x={area.left + area.width / 2} y={height - 4} text-anchor="middle">{featureNames[x]}</text>
		<text class="name" transform="translate(12 {area.top + area.height / 2}) rotate(-90)" text-anchor="middle">
			{featureNames[y]}
		</text>
		{@render marks?.({ sx, sy })}
		{#each points as p (p.r)}
			{@const color = colorOf ? colorOf(p.r) : classColor(p.label, theme.dark)}
			<!-- train: filled, with a 2 px surface ring so overlapping marks stay apart (1 px larger, as
			     the ring covers the edge); test: hollow -->
			<circle cx={p.cx} cy={p.cy} r={p.train ? R + 1 : R} fill={p.train ? color : 'var(--surface-raised)'}
				stroke={p.train ? 'var(--surface-raised)' : color} stroke-width="2" />
			{#if !p.train && wrong?.(p.r)}
				<path class="wrong" d="M{p.cx - R} {p.cy - R}L{p.cx + R} {p.cy + R}M{p.cx + R} {p.cy - R}L{p.cx - R} {p.cy + R}"
					data-testid="wrong" />
			{/if}
		{/each}
		{#if pin}<circle class="pin" cx={pin.cx} cy={pin.cy} r={R + 4} data-testid="pinned-point" />{/if}
		<!-- hit targets larger than the marks -->
		{#each points as p (p.r)}
			<circle cx={p.cx} cy={p.cy} r={R + 4} fill="transparent" role="presentation" class:pickable={!!onpick}
				data-testid="point" data-row={p.r}
				onpointerenter={() => (hover = p)} onpointerleave={() => (hover = null)} onclick={() => onpick?.(p.r)} />
		{/each}
		{#if hover}<circle class="ring" cx={hover.cx} cy={hover.cy} r={R + 3} />{/if}
	</svg>
	{#if hover}
		{@const row = rows[hover.r]}
		<div class="tip" style:left="{hover.cx + 10}px" style:top="{hover.cy - 10}px" role="tooltip">
			{#if stacked.length > 1}
				<div class="head">{stacked.length} rows here</div>
				{#each classNames as name, c}
					{@const n = stacked.filter((p) => p.label === c).length}
					{#if n}<div>{name}: {n}</div>{/if}
				{/each}
			{:else}
				<div class="head">{hover.train ? 'Train' : 'Test'} row {hover.r + 1} · {nameOf ? nameOf(hover.r) : classNames[hover.label]}</div>
			{/if}
			<div>{featureNames[x]} = {fmt(row[x])}</div>
			<div>{featureNames[y]} = {fmt(row[y])}</div>
			{#if stacked.length <= 1}
				{#each details?.(hover.r) ?? [] as line}<div>{line}</div>{/each}
			{/if}
		</div>
	{/if}
</div>

<style>
	.scatter {
		position: relative;
	}
	svg {
		position: relative; /* over the background */
		display: block;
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
	.wrong {
		stroke: var(--text);
		stroke-width: 1.5;
		pointer-events: none;
	}
	.ring,
	.pin {
		fill: none;
		stroke: var(--text);
		stroke-width: 1.5;
		pointer-events: none;
	}
	.pin {
		stroke-width: 2.5;
	}
	.pickable {
		cursor: pointer;
	}
	.tip {
		position: absolute;
		z-index: 1;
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
</style>
