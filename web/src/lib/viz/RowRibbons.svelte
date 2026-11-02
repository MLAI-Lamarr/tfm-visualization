<script lang="ts">
	// Wide curved ribbons from a matrix that shows every row (squeezed to its height) to the flow's
	// lines to its right, which list only some rows: one ribbon from the matrix's slice of the
	// listed rows to those rows, and one from each collapsed gap's slice to the gap's summary line.
	// Decoration only: never in the way of a click.
	import { lineHeight } from '#lib/layout.ts';
	import type { RowLine } from '#lib/state/app.svelte.ts';

	interface Props {
		lines: RowLine[];
		/** rows the matrix shows */
		rows: number;
		/** the matrix's top and height, in the lines' coordinates */
		top: number;
		size: number;
		/** the ribbons' run; they end `reach` past the svg's right edge (the gap to the next column) */
		width: number;
		reach: number;
		height: number;
	}

	let { lines, rows, top, size, width, reach, height }: Props = $props();

	/** room between neighboring ribbons */
	const INSET = 2;
	const gradient = `ribbon-${Math.random().toString(36).slice(2)}`;

	const ribbons = $derived.by(() => {
		const out: { from: [number, number]; to: [number, number]; hidden: boolean }[] = [];
		const rowY = (r: number) => top + (r / rows) * size;
		let listed: { first: number; last: number; y0: number; y1: number } | null = null;
		let y = 0;
		for (const line of lines) {
			const h = lineHeight(line);
			if (line.kind === 'row') {
				if (listed) [listed.last, listed.y1] = [line.row, y + h];
				else listed = { first: line.row, last: line.row, y0: y, y1: y + h };
			} else if (line.kind === 'gap' && !line.expanded) {
				const [r0, r1] = line.side === 'train' ? [0, line.count] : [rows - line.count, rows];
				out.push({ from: [rowY(r0), rowY(r1)], to: [y, y + h], hidden: true });
			}
			y += h;
		}
		if (listed) out.push({ from: [rowY(listed.first), rowY(listed.last + 1)], to: [listed.y0, listed.y1], hidden: false });
		return out;
	});

	function path({ from: [s0, s1], to: [t0, t1] }: (typeof ribbons)[number]) {
		const x = width + reach;
		const mid = x / 2;
		[s0, s1, t0, t1] = [s0 + INSET / 2, s1 - INSET / 2, t0 + INSET, t1 - INSET];
		return (
			`M 0 ${s0} C ${mid} ${s0}, ${mid} ${t0}, ${x} ${t0} L ${x} ${t1} ` +
			`C ${mid} ${t1}, ${mid} ${s1}, 0 ${s1} Z`
		);
	}
</script>

<svg {width} {height} aria-hidden="true">
	<defs>
		<linearGradient id={gradient} x1="0" x2="1" y1="0" y2="0">
			<stop offset="0%" style:stop-color="var(--series-1)" stop-opacity="0.45" />
			<stop offset="100%" style:stop-color="var(--series-1)" stop-opacity="0.14" />
		</linearGradient>
	</defs>
	{#each ribbons as r}
		<path class="ribbon" class:hidden-rows={r.hidden} d={path(r)} fill="url(#{gradient})" />
	{/each}
</svg>

<style>
	svg {
		display: block;
		flex: none;
		overflow: visible;
		pointer-events: none;
	}
	.ribbon.hidden-rows {
		opacity: 0.7;
	}
</style>
