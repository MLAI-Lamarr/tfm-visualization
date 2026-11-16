<script lang="ts">
	// The header of a cell or token column: one chip per sub-column (renderers/cells.ts), the
	// selected one filled and joined to its framed sub-column below like a tab. A click selects that
	// cell (and its token) or readout token.
	import { CELL_KINDS, SUB, shortLabel, subCount, subWidth } from '#lib/renderers/cells.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { cellLabel, tokenLabel } from '#lib/structure.ts';
	import type { Kind, TensorData } from '#lib/types.ts';

	let { app, kind, tensor }: { app: App; kind: Kind; tensor: TensorData } = $props();

	const cells = $derived(app.cells!);
	const tokens = $derived(kind === 'token_vectors');
	const names = $derived(app.dataset!.feature_names);
	const subs = $derived(
		Array.from({ length: subCount(kind, tensor, cells.readout, cells.count) }, (_, i) => {
			const readout = tokens && i < cells.readout ? i : null;
			const cell = tokens ? i - cells.readout : i;
			return {
				short: shortLabel(readout === null ? cells.features(cell) : null, readout),
				long: tokens ? tokenLabel(cells, i, names) : cellLabel(cells, i, names),
				selected: tokens ? i === app.token : i === app.cellIndex
			};
		})
	);
	const select = (i: number) => (tokens ? app.selectToken(i) : app.selectCell(i));
</script>

{#if CELL_KINDS.has(kind)}
	<div class="header" style:width="{subWidth(subs.length)}px" style:gap="{SUB.gap}px">
		{#each subs as sub, i (i)}
			<button class:selected={sub.selected} style:width="{SUB.width}px" title={sub.long}
				aria-label="Select {sub.long}" aria-pressed={sub.selected} onclick={() => select(i)}>{sub.short}</button>
		{/each}
	</div>
{/if}

<style>
	.header {
		display: flex;
		height: var(--cell-header-h);
		align-items: flex-end;
	}
	button {
		all: unset;
		box-sizing: border-box;
		flex: none;
		height: 16px;
		font-size: 9px;
		line-height: 14px;
		text-align: center;
		color: var(--text);
		background: var(--surface);
		border: 1px solid var(--border);
		border-bottom: none;
		border-radius: 4px 4px 0 0;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		cursor: pointer;
	}
	button:hover {
		border-color: var(--accent);
		color: var(--accent);
		background: var(--surface-raised);
	}
	/* the selected cell: a filled tab, joined to its sub-column's frame */
	button.selected {
		color: var(--bg);
		background: var(--accent);
		border-color: var(--accent);
		font-weight: 600;
		height: 18px;
		line-height: 16px;
		/* as wide as the sub-column's frame below */
		box-shadow: -1px 0 0 var(--accent), 1px 0 0 var(--accent);
	}
	button:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 1px;
	}
</style>
