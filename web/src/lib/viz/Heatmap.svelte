<script lang="ts">
	/**
	 * A matrix drawn one pixel per cell on a canvas, scaled up without smoothing. An SVG overlay
	 * marks the train/test split, masked columns and focus rows. Hover shows the cell; click
	 * picks the row.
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
		focus?: { row: number; label: string }[];
		describe: (r: number, c: number, value: number) => string[];
		onpick?: (row: number) => void;
		label: string;
	}

	let {
		view, kind, domain, width, height, splitRow, splitCol, shadeFromCol,
		focus = [], describe, onpick, label
	}: Props = $props();

	let canvas: HTMLCanvasElement;

	$effect(() => {
		const { rows, cols } = view;
		canvas.width = cols;
		canvas.height = rows;
		const ctx = canvas.getContext('2d')!;
		const image = ctx.createImageData(cols, rows);
		const color = scale(kind, domain, theme.dark);
		for (let r = 0; r < rows; r++) {
			for (let c = 0; c < cols; c++) color(view.get(r, c), image.data, (r * cols + c) * 4);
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
		if (hit) tooltip.show(event, describe(hit.r, hit.c, view.get(hit.r, hit.c)));
		else tooltip.hide();
	}

	function pick(event: MouseEvent) {
		const hit = cell(event);
		if (hit && onpick) onpick(hit.r);
	}
</script>

<div class="heatmap" style:width="{width}px" style:height="{height}px">
	<canvas
		bind:this={canvas}
		aria-label={label}
		onpointermove={hover}
		onpointerleave={() => tooltip.hide()}
		onclick={pick}
		class:pickable={!!onpick}
	></canvas>
	<svg viewBox="0 0 {view.cols} {view.rows}" preserveAspectRatio="none" aria-hidden="true">
		{#if shadeFromCol !== undefined && shadeFromCol < view.cols}
			<rect x={shadeFromCol} y="0" width={view.cols - shadeFromCol} height={view.rows} class="shade" />
		{/if}
		{#if splitRow !== undefined && splitRow < view.rows}
			<line x1="0" x2={view.cols} y1={splitRow} y2={splitRow} class="split" />
		{/if}
		{#if splitCol !== undefined && splitCol < view.cols}
			<line y1="0" y2={view.rows} x1={splitCol} x2={splitCol} class="split" />
		{/if}
		{#each focus as f}
			{#if f.row < view.rows}
				<rect x="0" y={f.row} width={view.cols} height="1" class="focus" />
			{/if}
		{/each}
	</svg>
	{#each focus as f}
		{#if f.row < view.rows}
			<span class="marker" style:top="{((f.row + 0.5) / view.rows) * 100}%">{f.label}</span>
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
