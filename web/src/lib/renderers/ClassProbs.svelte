<script lang="ts">
	// (rows, batch, classes): one 100%-stacked bar per row, classes in fixed color order.
	import { rowMatrix } from '#lib/tensor.ts';
	import { classColor } from '#lib/viz/colors.ts';
	import { theme } from '#lib/viz/theme.svelte.ts';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';
	import ClassLegend from '#lib/viz/ClassLegend.svelte';
	import { focusMarks, heatmapSize, rowName, type RendererProps } from './props.ts';

	let { tensor, ctx }: RendererProps = $props();

	const view = $derived(rowMatrix(tensor));
	const classes = $derived(ctx.classNames.length);
	const size = $derived(ctx.large ? { width: 420, height: Math.min(560, Math.max(240, view.rows * 8)) } : heatmapSize(view.rows, 1, ctx));
	let canvas: HTMLCanvasElement;

	$effect(() => {
		const dpr = devicePixelRatio || 1;
		const { width, height } = size;
		canvas.width = width * dpr;
		canvas.height = height * dpr;
		const g = canvas.getContext('2d')!;
		g.scale(dpr, dpr);
		const rowH = height / view.rows;
		const gap = rowH >= 4 ? 1 : 0;
		for (let r = 0; r < view.rows; r++) {
			let x = 0;
			for (let k = 0; k < classes; k++) {
				const w = view.get(r, k) * width;
				g.fillStyle = classColor(k, theme.dark);
				g.fillRect(x, r * rowH, Math.max(w - (w > 2 ? 1 : 0), 0), rowH - gap);
				x += w;
			}
		}
	});

	function row(event: PointerEvent | MouseEvent) {
		const rect = canvas.getBoundingClientRect();
		const r = Math.floor(((event.clientY - rect.top) / rect.height) * view.rows);
		return r >= 0 && r < view.rows ? r : null;
	}

	function hover(event: PointerEvent) {
		const r = row(event);
		if (r === null) return tooltip.hide();
		tooltip.show(event, [
			rowName(r, ctx),
			...ctx.classNames.map((name, k) => `${name}: ${(100 * view.get(r, k)).toFixed(1)}%`)
		]);
	}
</script>

<div class="wrap" style:width="{size.width}px" style:height="{size.height}px">
	<canvas
		bind:this={canvas}
		aria-label="Class probabilities for {view.rows} rows"
		onpointermove={hover}
		onpointerleave={() => tooltip.hide()}
		onclick={(e) => {
			const r = row(e);
			if (r !== null) ctx.pick(r);
		}}
	></canvas>
	<svg viewBox="0 0 1 {view.rows}" preserveAspectRatio="none" aria-hidden="true">
		<line x1="0" x2="1" y1={ctx.trainSize} y2={ctx.trainSize} class="split" />
		{#each focusMarks(ctx) as f}
			<rect x="0" y={f.row} width="1" height="1" class="focus" />
		{/each}
	</svg>
	{#each focusMarks(ctx) as f}
		<span class="marker" style:top="{((f.row + 0.5) / view.rows) * 100}%">{f.label}</span>
	{/each}
</div>
<ClassLegend names={ctx.classNames} />

<style>
	.wrap {
		position: relative;
	}
	canvas,
	svg {
		position: absolute;
		inset: 0;
		width: 100%;
		height: 100%;
	}
	canvas {
		cursor: pointer;
	}
	svg {
		pointer-events: none;
	}
	.split,
	.focus {
		stroke: var(--text);
		stroke-width: 1px;
		vector-effect: non-scaling-stroke;
		fill: none;
	}
	.marker {
		position: absolute;
		right: 100%;
		transform: translateY(-50%);
		margin-right: 3px;
		font-size: 9px;
		line-height: 1;
		pointer-events: none;
	}
</style>
