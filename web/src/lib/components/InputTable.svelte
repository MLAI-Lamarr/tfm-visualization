<script lang="ts">
	import { parseCell, type App } from '#lib/state/app.svelte.ts';
	import { at } from '#lib/tensor.ts';

	let { app }: { app: App } = $props();

	const dataset = $derived(app.dataset!);
	// Predictions belong to the last run; rows added since then have none.
	const pred = $derived(app.result?.outputs[app.manifest!.view.final.pred]);
</script>

<div class="split">
	<label for="train-size">Train rows</label>
	<input
		id="train-size"
		type="range"
		min="1"
		max={app.cells.length - 1}
		value={app.trainSize}
		oninput={(e) => app.setTrainSize(e.currentTarget.valueAsNumber)}
	/>
	<span class="count">{app.trainSize} train · {app.cells.length - app.trainSize} test</span>
</div>

<div class="scroll">
	<table>
		<thead>
			<tr>
				<th>#</th>
				{#each dataset.feature_names as name}<th title={name}>{name}</th>{/each}
				<th>Label</th>
				<th>Prediction</th>
				<th></th>
			</tr>
		</thead>
		<tbody>
			{#each app.cells as row, r}
				{#if r === app.trainSize}
					<tr class="divider"><td colspan={row.length + 4}>test rows: the label is only used for accuracy</td></tr>
				{/if}
				<tr class:test={r >= app.trainSize}>
					<td class="index">
						<button class="focus" aria-label="Focus this row in the forward pass" title="Focus this row in the forward pass" onclick={() => app.pick(r)}
							disabled={!app.result || r >= app.result.rows}>
							{r}{#if app.result && r === app.focusTrain}<span class="mark">tr</span>{/if}{#if app.result && r === app.focusTest}<span class="mark">te</span>{/if}
						</button>
					</td>
					{#each row as cell, c}
						<td>
							<input
								class="cell"
								class:invalid={parseCell(cell) === null}
								value={cell}
								aria-label={`row ${r} ${dataset.feature_names[c]}`}
								oninput={(e) => app.setCell(r, c, e.currentTarget.value)}
							/>
						</td>
					{/each}
					<td>
						<select value={app.labels[r]} onchange={(e) => app.setLabel(r, Number(e.currentTarget.value))}>
							{#if r >= app.trainSize}<option value={-1}>unknown</option>{/if}
							{#each dataset.class_names as name, k}<option value={k}>{name}</option>{/each}
						</select>
					</td>
					<td class="pred">
						{#if pred && r >= app.result!.trainSize && r < app.result!.rows}
							{dataset.class_names[at(pred, r, 0)]}
						{/if}
					</td>
					<td>
						<button class="delete" title="Delete row" aria-label={`delete row ${r}`}
							disabled={app.cells.length <= 2} onclick={() => app.deleteRow(r)}>×</button>
					</td>
				</tr>
			{/each}
		</tbody>
	</table>
</div>
<button class="add" onclick={() => app.addRow()}>+ Add row</button>

<style>
	.split {
		display: flex;
		align-items: center;
		gap: 10px;
		margin-bottom: 8px;
	}
	.split input {
		flex: 1;
	}
	.count {
		color: var(--muted);
		font-variant-numeric: tabular-nums;
	}
	.scroll {
		max-height: 70vh;
		overflow: auto;
		border: 1px solid var(--border);
		border-radius: 6px;
	}
	table {
		border-collapse: collapse;
		width: 100%;
		font-size: 13px;
	}
	th {
		position: sticky;
		top: 0;
		background: var(--surface);
		text-align: left;
		font-weight: 500;
		padding: 4px 6px;
		max-width: 64px;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	td {
		padding: 1px 4px;
	}
	tr.test {
		background: var(--test-bg);
	}
	.divider td {
		text-align: center;
		font-size: 11px;
		color: var(--muted);
		border-top: 2px solid var(--accent);
		padding: 2px;
	}
	.index .focus {
		all: unset;
		cursor: pointer;
		color: var(--muted);
		font-variant-numeric: tabular-nums;
		white-space: nowrap;
	}
	.index .focus:focus-visible {
		outline: 2px solid var(--accent);
	}
	.mark {
		margin-left: 3px;
		font-size: 9px;
		color: var(--text);
		border: 1px solid var(--text);
		border-radius: 3px;
		padding: 0 2px;
	}
	.cell {
		width: 44px;
		font: inherit;
		font-variant-numeric: tabular-nums;
		background: transparent;
		color: inherit;
		border: 1px solid transparent;
		border-radius: 3px;
		padding: 2px 4px;
	}
	.cell:hover,
	.cell:focus {
		border-color: var(--border);
	}
	.cell.invalid {
		border-color: var(--danger);
	}
	.pred {
		color: var(--accent);
	}
	.delete {
		border: none;
		background: none;
		color: var(--muted);
		cursor: pointer;
	}
	.add {
		margin-top: 8px;
	}
</style>
