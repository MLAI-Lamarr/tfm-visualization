<script lang="ts">
	/**
	 * A matrix drawn one pixel per cell on a canvas, scaled up (or down) by CSS without
	 * smoothing. An SVG overlay marks the train/test split, masked columns, the pinned and hovered
	 * rows, and optionally separates the rows. Hover shows the cell; click picks the row. With
	 * `rowSpan` > 1, every `rowSpan` canvas rows form one logical row (e.g. Q, K, V of a row): rows,
	 * the split, outlines, picking and hover are in logical rows.
	 */
	import type { MatrixView } from '#lib/tensor.ts';
	import { scale, type ScaleKind } from './colors.ts';
	import { theme } from './theme.svelte.ts';
	import { tooltip } from './tooltip.svelte.ts';

	interface Props {
		view: MatrixView;
		kind: ScaleKind;
		domain: number;
		width: number;
		height: number;
		/** rows >= splitRow are test rows */
		splitRow?: number;
		/** columns >= splitCol are test rows (attention keys) */
		splitCol?: number;
		/** dim columns >= shadeFromCol (keys the queries cannot attend to) */
		shadeFromCol?: number;
		/** outlined rows; a label is drawn left of the matrix */
		focus?: { row: number; label?: string; hover?: boolean }[];
		/** thin gaps between rows, so each row reads as its own strip */
		separateRows?: boolean;
		/** canvas rows per logical row */
		rowSpan?: number;
		/** sub = the canvas row within the logical row */
		describe: (r: number, c: number, value: number, sub: number) => string[];
		onpick?: (row: number) => void;
		/** the row under the pointer, null on leave */
		onhoverrow?: (row: number | null) => void;
		label: string;
	}

	let {
		view, kind, domain, width, height, splitRow, splitCol, shadeFromCol,
		focus = [], separateRows = false, rowSpan = 1, describe, onpick, onhoverrow, label
	}: Props = $props();

	const logicalRows = $derived(view.rows / rowSpan);

	let canvas: HTMLCanvasElement;

	// What the canvas shows, read through deriveds: props passed down through a spread (or from a
	// render context rebuilt on hover) are re-read whenever any part of it changes; an equal matrix,
	// scale and domain stop here, so the canvas is redrawn only when its pixels change.
	const pixels = $derived(view);
	const scaleKind = $derived(kind);
	const scaleDomain = $derived(domain);

	$effect(() => {
		const matrix = pixels;
		const { rows, cols } = matrix;
		canvas.width = cols;
		canvas.height = rows;
		const ctx = canvas.getContext('2d')!;
		const image = ctx.createImageData(cols, rows);
		const color = scale(scaleKind, scaleDomain, theme.dark);
		for (let r = 0; r < rows; r++) {
			for (let c = 0; c < cols; c++) color(matrix.get(r, c), image.data, (r * cols + c) * 4);
		}
		ctx.putImageData(image, 0, 0);
	});

	function cell(event: PointerEvent | MouseEvent) {
		const rect = canvas.getBoundingClientRect();
		const r = Math.floor(((event.clientY - rect.top) / rect.height) * view.rows);
		const c = Math.floor(((event.clientX - rect.left) / rect.width) * view.cols);
		return r >= 0 && r < view.rows && c >= 0 && c < view.cols ? { r, c } : null;
	}

	function hover(event: PointerEvent) {
		const hit = cell(event);
		if (hit) tooltip.show(event, describe(Math.floor(hit.r / rowSpan), hit.c, view.get(hit.r, hit.c), hit.r % rowSpan));
		else tooltip.hide();
		onhoverrow?.(hit ? Math.floor(hit.r / rowSpan) : null);
	}

	function leave() {
		tooltip.hide();
		onhoverrow?.(null);
	}

	function pick(event: MouseEvent) {
		const hit = cell(event);
		if (hit && onpick) onpick(Math.floor(hit.r / rowSpan));
	}
</script>

<div class="heatmap" style:width="{width}px" style:height="{height}px">
	<canvas
		bind:this={canvas}
		aria-label={label}
		onpointermove={hover}
		onpointerleave={leave}
		onclick={pick}
		class:pickable={!!onpick}
	></canvas>
	<svg viewBox="0 0 {view.cols} {view.rows}" preserveAspectRatio="none" aria-hidden="true">
		{#if shadeFromCol !== undefined && shadeFromCol < view.cols}
			<rect x={shadeFromCol} y="0" width={view.cols - shadeFromCol} height={view.rows} class="shade" />
		{/if}
		{#if splitRow !== undefined && splitRow < logicalRows}
			<line x1="0" x2={view.cols} y1={splitRow * rowSpan} y2={splitRow * rowSpan} class="split" />
		{/if}
		{#if splitCol !== undefined && splitCol < view.cols}
			<line y1="0" y2={view.rows} x1={splitCol} x2={splitCol} class="split" />
		{/if}
		{#if separateRows}
			{#each { length: view.rows - 1 } as _, r}
				<line x1="0" x2={view.cols} y1={r + 1} y2={r + 1} class="gap" class:sub={(r + 1) % rowSpan !== 0} />
			{/each}
		{/if}
		{#each focus as f}
			{#if f.row >= 0 && f.row < logicalRows}
				<rect x="0" y={f.row * rowSpan} width={view.cols} height={rowSpan} class="focus" class:hover={f.hover} />
			{/if}
		{/each}
	</svg>
	{#each focus as f}
		{#if f.label && f.row >= 0 && f.row < logicalRows}
			<span class="marker" style:top="{((f.row + 0.5) / logicalRows) * 100}%">{f.label}</span>
		{/if}
	{/each}
</div>

<style>
	.heatmap {
		position: relative;
		flex: none;
	}
	canvas,
	svg {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
	}
	canvas {
		image-rendering: pixelated;
		border-radius: 2px;
	}
	canvas.pickable {
		cursor: pointer;
	}
	svg {
		pointer-events: none;
		overflow: visible;
	}
	.split {
		stroke: var(--text);
		stroke-width: 1px;
		vector-effect: non-scaling-stroke;
	}
	.focus {
		fill: none;
		stroke: var(--text);
		stroke-width: 1px;
		vector-effect: non-scaling-stroke;
	}
	.focus.hover {
		stroke: var(--muted);
		stroke-dasharray: 2 2;
	}
	.gap {
		stroke: var(--bg);
		stroke-width: 2px;
		vector-effect: non-scaling-stroke;
	}
	.gap.sub {
		stroke-width: 1px;
	}
	.shade {
		fill: var(--bg);
		opacity: 0.55;
	}
	.marker {
		position: absolute;
		right: 100%;
		transform: translateY(-50%);
		margin-right: 3px;
		font-size: 9px;
		line-height: 1;
		color: var(--text);
		pointer-events: none;
		white-space: nowrap;
	}
</style>
