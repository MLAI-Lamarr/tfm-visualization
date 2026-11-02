<script lang="ts">
	// A rows x cols matrix as one strip per listed row, aligned to the flow's lines: runs of
	// consecutive rows share a heatmap, the train/test border becomes a spacer and a collapsed gap a
	// "⋮" for its hidden rows.
	// With `rowSpan` > 1, the view has `rowSpan` stacked sub-strips (canvas rows) per row.
	import { nr } from '#lib/numbering.ts';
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
		describe: (r: number, c: number, value: number, sub: number) => string[];
		rowSpan?: number;
		onpick: (row: number) => void;
		onhover: (row: number | null) => void;
		label: string;
	}

	let { view, kind, domain, width, lines, focus, hover, describe, rowSpan = 1, onpick, onhover, label }: Props =
		$props();

	const count = $derived(view.rows / rowSpan);
	const parts = $derived(blocks(lines).filter((b) => b.kind === 'space' || b.from < count));

	function rows(from: number, to: number): MatrixView {
		const offset = from * rowSpan;
		return { rows: (Math.min(to, count) - from) * rowSpan, cols: view.cols, get: (r, c) => view.get(r + offset, c) };
	}
</script>

<div class="strips" style:width="{width}px">
	{#each parts as b}
		{#if b.kind === 'space'}
			<div style:height="{b.height}px" class="space">
				{#if b.hidden}<div class="hidden-rows" title="{b.hidden} rows hidden (expand them in the table)">⋮</div>{/if}
			</div>
		{:else}
			{@const sub = rows(b.from, b.to)}
			<Heatmap
				view={sub}
				{kind}
				{domain}
				{width}
				height={(sub.rows / rowSpan) * LAYOUT.row}
				separateRows
				{rowSpan}
				focus={[
					{ row: focus - b.from },
					...(hover !== null && hover !== focus ? [{ row: hover - b.from, hover: true }] : [])
				]}
				describe={(r, c, v, s) => describe(r + b.from, c, v, s)}
				onpick={(r) => onpick(r + b.from)}
				onhoverrow={(r) => onhover(r === null ? null : r + b.from)}
				label={`${label}, rows ${nr(b.from)}–${b.to}`}
			/>
		{/if}
	{/each}
</div>

<style>
	.strips {
		display: flex;
		flex-direction: column;
	}
	.space {
		display: flex;
	}
	.hidden-rows {
		flex: 1;
		display: flex;
		align-items: center;
		justify-content: center;
		font-size: 12px;
		line-height: 1;
		color: var(--muted);
	}
</style>
