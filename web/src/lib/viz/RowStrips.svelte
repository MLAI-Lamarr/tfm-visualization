<script lang="ts">
	// A rows x cols matrix as one strip per listed row, aligned to the flow's lines: runs of
	// consecutive rows share a heatmap, the train/test border becomes a spacer and a collapsed gap a
	// "⋮" for its hidden rows.
	// With `rowSpan` > 1, the view has `rowSpan` stacked sub-strips (canvas rows) per row.
	import { nr } from '#lib/numbering.ts';
	import { blocks, LAYOUT, type Block } from '#lib/layout.ts';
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

	// The parents pass props partly by spread (stripProps), which makes every prop read depend on the
	// whole spread, hover included. Read through deriveds, an unchanged matrix and row span stop there,
	// so the heatmaps are not redrawn when only the hovered row changes.
	const matrix = $derived(view);
	const span = $derived(rowSpan);
	const count = $derived(matrix.rows / span);
	// compared as a string, so a new but equal lines array (e.g. a rebuilt render context on hover)
	// changes nothing below and the heatmaps are not redrawn
	const key = $derived(JSON.stringify(blocks(lines).filter((b) => b.kind === 'space' || b.from < count)));
	const parts = $derived(
		(JSON.parse(key) as Block[]).map((b) => ({ block: b, sub: b.kind === 'rows' ? rows(b.from, b.to) : null }))
	);

	function rows(from: number, to: number): MatrixView {
		const offset = from * span;
		const m = matrix;
		return { rows: (Math.min(to, count) - from) * span, cols: m.cols, get: (r, c) => m.get(r + offset, c) };
	}
</script>

<div class="strips" style:width="{width}px">
	{#each parts as { block: b, sub }}
		{#if b.kind === 'space'}
			<div style:height="{b.height}px" class="space">
				{#if b.hidden}<div class="hidden-rows" title="{b.hidden} rows hidden (expand them in the table)">⋮</div>{/if}
			</div>
		{:else}
			<Heatmap
				view={sub!}
				{kind}
				{domain}
				{width}
				height={(sub!.rows / rowSpan) * LAYOUT.row}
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
