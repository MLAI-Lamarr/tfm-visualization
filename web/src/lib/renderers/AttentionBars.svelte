<script lang="ts">
	// One query row's values over its keys, as columns from a shared baseline: by default the train-row
	// keys (a click pins the key row); `keys` / `keyName` for other keys (tokens, inducing points).
	import { nr } from '#lib/numbering.ts';
	import type { MatrixView } from '#lib/tensor.ts';
	import { formatValue } from '#lib/viz/domain.ts';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';
	import { rowName, type RenderContext } from './props.ts';

	let {
		view,
		row,
		ctx,
		title,
		keys: keyCount,
		keyName,
		over = 'the train rows',
		heads
	}: {
		view: MatrixView;
		row: number;
		ctx: RenderContext;
		title: string;
		/** how many keys (default: the train rows) */
		keys?: number;
		/** a key's name (default: its row, and a click pins it) */
		keyName?: (c: number) => string;
		/** what the keys are, for the caption */
		over?: string;
		/** which head, for the caption (default: the selected one) */
		heads?: string;
	} = $props();

	const HEIGHT = 64;
	const keys = $derived(Array.from({ length: Math.min(keyCount ?? ctx.trainSize, view.cols) }, (_, c) => view.get(row, c)));
	const extent = $derived(Math.max(...keys.map(Math.abs), 1e-9));
	const hasNegative = $derived(keys.some((v) => v < 0));
	const base = $derived(hasNegative ? HEIGHT / 2 : HEIGHT);
	const scaleY = $derived((hasNegative ? HEIGHT / 2 : HEIGHT) / extent);
	const width = $derived(Math.max(keys.length * (keys.length > 60 ? 4 : 10), 200));
	const step = $derived(width / Math.max(keys.length, 1));
</script>

<figure>
	<figcaption>{title} of {rowName(row, ctx)} over {over} ({heads ?? `head ${nr(ctx.head)}`})</figcaption>
	<svg viewBox="0 0 {width} {HEIGHT}" style:max-width="{width}px" role="img"
		aria-label="{title} of row {nr(row)} over {keys.length} keys">
		<line x1="0" x2={width} y1={base} y2={base} class="baseline" />
		{#each keys as v, c}
			{@const h = Math.abs(v) * scaleY}
			<rect
				x={c * step + step * 0.15}
				y={v >= 0 ? base - h : base}
				width={Math.min(step * 0.7, 24)}
				height={Math.max(h, 0.5)}
				rx="1"
				class="bar"
				class:signed={hasNegative}
				class:negative={v < 0}
				role="presentation"
				onpointermove={(e) => tooltip.show(e, [`key: ${keyName ? keyName(c) : rowName(c, ctx)}`, `${title}: ${formatValue(v)}`])}
				onpointerleave={() => tooltip.hide()}
				onclick={() => !keyName && ctx.pick(c)}
			/>
		{/each}
	</svg>
</figure>

<style>
	figure {
		margin: 0;
	}
	figcaption {
		font-size: 12px;
		color: var(--muted);
		margin-bottom: 4px;
	}
	svg {
		width: 100%;
		height: 64px;
		display: block;
	}
	.baseline {
		stroke: var(--axis);
		stroke-width: 1px;
	}
	.bar {
		fill: var(--series-1);
		cursor: pointer;
	}
	.bar.signed {
		fill: var(--series-pos);
	}
	.bar.signed.negative {
		fill: var(--series-neg);
	}
</style>
