<script lang="ts">
	// A rows x cols matrix as one strip per listed row, aligned to the flow's lines: runs of
	// consecutive rows share a heatmap, collapsed gaps and the train/test border become spacers.
	import { blocks, LAYOUT } from '#lib/layout.ts';
	import type { RowLine } from '#lib/state/app.svelte.ts';
	import type { MatrixView } from '#lib/tensor.ts';
	import type { ScaleKind } from './colors.ts';
	import Heatmap from './Heatmap.svelte';

	interface Props {
		view: MatrixView;
		kind: ScaleKind;
		domain: number;
		width: number;
		lines: RowLine[];
		focus: number;
		hover: number | null;
		describe: (r: number, c: number, value: number) => string[];
		onpick: (row: number) => void;
		onhover: (row: number | null) => void;
		label: string;
	}

	let { view, kind, domain, width, lines, focus, hover, describe, onpick, onhover, label }: Props = $props();

	const parts = $derived(blocks(lines).filter((b) => b.kind === 'space' || b.from < view.rows));

	function rows(from: number, to: number): MatrixView {
		return { rows: Math.min(to, view.rows) - from, cols: view.cols, get: (r, c) => view.get(r + from, c) };
	}
</script>

<div class="strips" style:width="{width}px">
	{#each parts as b}
		{#if b.kind === 'space'}
			<div style:height="{b.height}px"></div>
		{:else}
			{@const sub = rows(b.from, b.to)}
			<Heatmap
				view={sub}
				{kind}
				{domain}
				{width}
				height={sub.rows * LAYOUT.row}
				separateRows
				focus={[
					{ row: focus - b.from },
					...(hover !== null && hover !== focus ? [{ row: hover - b.from, hover: true }] : [])
				]}
				describe={(r, c, v) => describe(r + b.from, c, v)}
				onpick={(r) => onpick(r + b.from)}
				onhoverrow={(r) => onhover(r === null ? null : r + b.from)}
				label={`${label}, rows ${b.from}–${b.to - 1}`}
			/>
		{/if}
	{/each}
</div>

<style>
	.strips {
		display: flex;
		flex-direction: column;
	}
</style>
