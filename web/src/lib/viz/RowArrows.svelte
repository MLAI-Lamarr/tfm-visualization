<script lang="ts">
	// Arrows from one sub-strip of the flow's lines (left of this svg) into one point: the query row
	// of a matrix to the right. Every listed key row gets an equal arrow from the sub-strip at
	// `at` (a fraction of the row's height: K = 1/2, V = 5/6 of a Q / K / V row); a collapsed gap of
	// key rows gets one arrow for all of them, from a brace. Optionally the query row's Q sub-strip
	// gets its own arrow. Each row's arrow starts after a label beside its sub-strip ("q", "k" or "v":
	// row | k →). Only rows < keyCount are keys. With `around`, the arrows bundle above an
	// obstacle (a matrix between the rows and the target) and drop down to the target past it.
	import { LAYOUT, lineHeight, linesHeight } from '#lib/layout.ts';
	import type { RowLine } from '#lib/state/app.svelte.ts';

	interface Props {
		lines: RowLine[];
		/** rows < keyCount are keys (the train rows) */
		keyCount: number;
		/** where in a row the key arrows start, as a fraction of its height */
		at: number;
		/** y of the arrows' target, from the top of the first line */
		target: number;
		/** x of the target; the arrows end at the svg's right edge */
		width: number;
		/** how far left of the svg the arrows start (the gap to the previous column) */
		reach: number;
		tone: 'key' | 'value';
		/** the query row, for an arrow from its Q sub-strip */
		query?: number;
		/** draw the braces (off when another set of arrows already draws them) */
		braces?: boolean;
		/** route above an obstacle spanning x from..to, at height y */
		around?: { from: number; to: number; y: number };
		/** where in its row the query arrow starts (default: the Q sub-strip, 1/6) */
		queryAt?: number;
		/** label each arrow with its sub-strip's letter (off for plain vectors) */
		letters?: boolean;
		/** arrows that cross colored strips: thicker, each over a halo of the background */
		halo?: boolean;
	}

	let { lines, keyCount, at, target, width, reach, tone, query, braces = true, around, queryAt = 1 / 6, letters = true, halo = false }: Props =
		$props();

	const BRACE = 7;
	/** room for the "q" / "k" / "v" label at the start of an arrow: row | k → */
	const label = $derived(letters ? 9 : 2);
	/** the sub-strip a key arrow starts from: K for the scores, V for the value arrows */
	const letter = $derived(tone === 'key' ? 'k' : 'v');

	const curve = (x1: number, y1: number) => {
		const x2 = width - 1;
		if (around) {
			const [a, b] = [(x1 + around.from) / 2, (around.to + x2) / 2];
			return (
				`M ${x1} ${y1} C ${a} ${y1}, ${a} ${around.y}, ${around.from} ${around.y} L ${around.to} ${around.y} ` +
				`C ${b} ${around.y}, ${b} ${target}, ${x2} ${target}`
			);
		}
		const mid = (x1 + x2) / 2;
		return `M ${x1} ${y1} C ${mid} ${y1}, ${mid} ${target}, ${x2} ${target}`;
	};

	const shapes = $derived.by(() => {
		const arrows: string[] = [];
		/** y of every key row's arrow, for its label */
		const starts: number[] = [];
		const gaps: { d: string; label: string; y: number }[] = [];
		let queryArrow: { d: string; y: number } | null = null;
		let y = 0;
		for (const line of lines) {
			const h = lineHeight(line);
			// the Q sub-strip's center is at 1/6 of the row
			if (line.kind === 'row' && line.row === query) {
				queryArrow = { d: curve(-reach + label, y + h * queryAt), y: y + h * queryAt };
			}
			if (line.kind === 'row' && line.row < keyCount) {
				arrows.push(curve(-reach + label, y + h * at));
				starts.push(y + h * at);
			}
			if (line.kind === 'gap' && line.side === 'train' && !line.expanded) {
				const [top, bottom, mid] = [y + 3, y + h - 3, y + h / 2];
				const x = -reach + 1;
				gaps.push({
					d: `M ${x} ${top} Q ${x + BRACE / 2} ${top}, ${x + BRACE / 2} ${mid - 4} L ${x + BRACE} ${mid} ` +
						`L ${x + BRACE / 2} ${mid + 4} Q ${x + BRACE / 2} ${bottom}, ${x} ${bottom}`,
					label: `${line.count}`,
					y: mid
				});
				arrows.push(curve(x + BRACE, mid));
			}
			y += h;
		}
		return { arrows, starts, gaps, queryArrow };
	});
</script>

<svg class={tone} class:halo {width} height={Math.max(linesHeight(lines), LAYOUT.row)} aria-hidden="true">
	<!-- every halo first, so no halo hides another arrow -->
	{#if halo}
		{#each shapes.arrows as d}<path class="under" {d} />{/each}
		{#if shapes.queryArrow}<path class="under query-under" d={shapes.queryArrow.d} />{/if}
	{/if}
	{#each shapes.arrows as d}
		<path class="arrow" {d} />
	{/each}
	<!-- each in line with its arrow, which starts right after it -->
	{#each letters ? shapes.starts : [] as y}
		<text class="letter" x={-reach + 1} {y} dominant-baseline="central">{letter}</text>
	{/each}
	{#if braces}
		{#each shapes.gaps as b}
			<path class="brace" d={b.d} />
			<text x={-reach + BRACE + 2} y={b.y - 3}>{b.label}</text>
		{/each}
	{/if}
	{#if shapes.queryArrow}
		<path class="query" d={shapes.queryArrow.d} />
		<!-- in line with the arrow, which starts right after it -->
		{#if letters}<text class="q" x={-reach + 1} y={shapes.queryArrow.y} dominant-baseline="central">q</text>{/if}
	{/if}
	{#if shapes.arrows.length || shapes.queryArrow}
		<path class="head" d="M {width - 7} {target - 3} L {width - 1} {target} L {width - 7} {target + 3} z" />
	{/if}
</svg>

<style>
	svg {
		display: block;
		flex: none;
		overflow: visible;
		/* decoration: never in the way of the matrices' clicks */
		pointer-events: none;
		--tone: var(--series-1);
	}
	svg.value {
		--tone: var(--series-3);
	}
	.arrow {
		fill: none;
		stroke: var(--tone);
		stroke-width: 1px;
		opacity: 0.55;
	}
	.head {
		fill: var(--tone);
	}
	.under {
		fill: none;
		stroke: var(--bg);
		stroke-width: 4px;
		stroke-linecap: round;
	}
	.query-under {
		stroke-width: 5.5px;
	}
	.halo .arrow {
		stroke-width: 1.5px;
		opacity: 0.9;
	}
	.halo .query {
		stroke-width: 2.5px;
	}
	.halo .head {
		stroke: var(--bg);
		stroke-width: 1px;
	}
	.query {
		fill: none;
		stroke: var(--series-2);
		stroke-width: 1.5px;
	}
	text.q {
		fill: var(--series-2);
		font-weight: 600;
	}
	text.letter {
		fill: var(--tone);
		font-weight: 600;
	}
	.brace {
		fill: none;
		stroke: var(--text);
		stroke-width: 1px;
	}
	text {
		font-size: 9px;
		fill: var(--muted);
	}
</style>
