<script lang="ts">
	// A thumbnail scatter of two features by class (the formula creator's template cards): no axes,
	// no interaction. Input data only. Rows with a missing value are left out. Regression: colored by the
	// target, and one feature is drawn against the target.
	import { classColor } from './colors.ts';
	import { targetScale } from './target.ts';
	import { theme } from './theme.svelte.ts';

	let {
		rows,
		labels,
		x = 0,
		y = 1,
		width = 64,
		height = 44,
		regression = false
	}: { rows: number[][]; labels: number[]; x?: number; y?: number; width?: number; height?: number; regression?: boolean } =
		$props();

	const scale = $derived(targetScale(labels));
	const shown = $derived(regression && (rows[0]?.length ?? 0) === 1 ? rows.map((r, i) => [r[0], labels[i]]) : rows);
	const color = (c: number) => (regression ? scale.color(c, theme.dark) : classColor(c, theme.dark));

	const PAD = 3;
	const points = $derived.by(() => {
		const kept = shown.flatMap((r, i) => (Number.isFinite(r[x]) && Number.isFinite(r[y]) ? [[r[x], r[y], labels[i]]] : []));
		const extent = (k: number) => {
			const v = kept.map((p) => p[k]);
			const lo = Math.min(...v);
			const hi = Math.max(...v);
			return hi > lo ? [lo, hi] : [lo - 1, lo + 1];
		};
		const [x0, x1] = extent(0);
		const [y0, y1] = extent(1);
		return kept.map(([a, b, c]) => ({
			cx: PAD + ((a - x0) / (x1 - x0)) * (width - 2 * PAD),
			cy: height - PAD - ((b - y0) / (y1 - y0)) * (height - 2 * PAD),
			c
		}));
	});
</script>

<svg {width} {height} aria-hidden="true">
	{#each points as p}<circle cx={p.cx} cy={p.cy} r="1.7" fill={color(p.c)} />{/each}
</svg>
