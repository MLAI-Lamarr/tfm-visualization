<script lang="ts">
	// Curved lines from one query row to the listed train rows it attends to; width and opacity
	// follow the attention probability. Keys hidden in a collapsed gap get no line.
	import { linesHeight, rowCenters } from '#lib/layout.ts';
	import type { RowLine } from '#lib/state/app.svelte.ts';
	import type { MatrixView } from '#lib/tensor.ts';

	interface Props {
		/** queries x keys */
		view: MatrixView;
		lines: RowLine[];
		/** the query row, or null for none */
		row: number | null;
		trainSize: number;
		width: number;
	}

	let { view, lines, row, trainSize, width }: Props = $props();

	const centers = $derived(rowCenters(lines));
	const arcs = $derived.by(() => {
		const y0 = row === null ? undefined : centers.get(row);
		if (row === null || y0 === undefined || row >= view.rows) return [];
		const out: { d: string; p: number }[] = [];
		for (const [key, y1] of centers) {
			if (key >= trainSize || key >= view.cols) continue;
			const p = view.get(row, key);
			const bend = Math.min(width - 2, 6 + Math.abs(y1 - y0) * 0.25);
			out.push({ d: `M ${width} ${y0} C ${width - bend} ${y0}, ${width - bend} ${y1}, ${width} ${y1}`, p });
		}
		return out;
	});
</script>

<svg {width} height={linesHeight(lines)} aria-hidden="true">
	{#each arcs as arc}
		<path d={arc.d} stroke-width={0.5 + 5 * arc.p} opacity={0.25 + 0.75 * arc.p} />
	{/each}
</svg>

<style>
	svg {
		display: block;
		flex: none;
		overflow: visible;
	}
	path {
		fill: none;
		stroke: var(--series-1);
		stroke-linecap: round;
	}
</style>
