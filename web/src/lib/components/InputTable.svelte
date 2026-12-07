<script lang="ts">
	// The input rows, read-only: BORDER_ROWS on each side of the train/test border, the rest
	// collapsed into expandable lines; the first feature, the others collapsed into "…"; the label
	// y and, for test rows, the prediction ŷ. Drag the border (or use the arrow keys on it) to
	// move the split. Its lines are the flow's lines, so every stage column aligns to its rows.
	// Click a row's index to pin it.
	import { nr } from '#lib/numbering.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { at } from '#lib/tensor.ts';
	import { tick } from 'svelte';
	import { classColor } from '#lib/viz/colors.ts';
	import { theme } from '#lib/viz/theme.svelte.ts';
	import { formatTarget } from '#lib/viz/target.ts';

	let { app }: { app: App } = $props();

	const dataset = $derived(app.dataset!);
	const features = $derived(app.expandedFeatures ? dataset.feature_names.map((_, c) => c) : [0]);
	const hidden = $derived(dataset.feature_names.length - 1);
	/** the features of the cell the flow shows (models with cells) */
	const inCell = $derived(new Set(app.cells?.features(app.cellIndex) ?? []));
	const columns = $derived(features.length + (hidden > 0 ? 1 : 0) + 4);
	// Predictions only while they belong to the shown input
	// the guided tour keeps the predictions back until its prediction step
	const pred = $derived(app.stale || app.predictionsHidden ? undefined : app.result?.outputs[app.manifest!.structure.final.pred]);
	// regression: y and ŷ are numbers on one color scale, ŷ's tooltip gives its 10–90% interval
	const regression = $derived(dataset.task === 'regression');
	const final = $derived(app.manifest?.structure.final);
	const interval = $derived(
		regression && pred && final && 'lower' in final
			? { lower: app.result!.outputs[final.lower], upper: app.result!.outputs[final.upper] }
			: undefined
	);
	const intervalNote = (r: number) =>
		interval ? `ŷ = ${formatTarget(at(pred!, r, 0))}, 10–90% interval [${formatTarget(at(interval.lower, r, 0))}, ${formatTarget(at(interval.upper, r, 0))}]` : '';
	const number = new Intl.NumberFormat('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 4, useGrouping: false });
	const format = (v: number) => (Number.isNaN(v) ? '–' : number.format(v));

	// Tracked on the window: the border row is re-rendered as the split moves under the pointer.
	let drag: { y: number; trainSize: number; rowHeight: number } | null = null;

	function startDrag(e: PointerEvent) {
		e.preventDefault();
		const rowHeight = parseFloat(getComputedStyle(e.currentTarget as HTMLElement).getPropertyValue('--row-h')) || 22;
		drag = { y: e.clientY, trainSize: app.trainSize, rowHeight };
	}

	function moveDrag(e: PointerEvent) {
		if (drag) app.setTrainSize(drag.trainSize + (e.clientY - drag.y) / drag.rowHeight);
	}

	const STEPS: Record<string, number> = { ArrowUp: -1, ArrowDown: 1, PageUp: -5, PageDown: 5 };

	async function key(e: KeyboardEvent) {
		if (e.key in STEPS) {
			e.preventDefault();
			app.setTrainSize(app.trainSize + STEPS[e.key]);
			// the border row moves in the DOM as the split changes, which drops focus
			await tick();
			document.querySelector<HTMLElement>('[data-split-handle]')?.focus();
		}
	}

</script>

<svelte:window onpointermove={moveDrag} onpointerup={() => (drag = null)} onpointercancel={() => (drag = null)} />

<table>
	<thead>
		<tr>
			<th class="index">#</th>
			{#each features as c}
				<th class="num" class:in-cell={inCell.has(c)} title={dataset.feature_names[c]}>
					{#if app.cells}
						<button class="feature" aria-label="Show the cell of {dataset.feature_names[c]}"
							title="{dataset.feature_names[c]}: show the cell (feature group) that starts with it"
							onclick={() => app.selectFeature(c)}>{dataset.feature_names[c]}</button>
					{:else}{dataset.feature_names[c]}{/if}
				</th>
			{/each}
			{#if hidden > 0}
				<th class="more">
					<button
						aria-expanded={app.expandedFeatures}
						title={app.expandedFeatures ? 'Collapse the features' : `Show all ${hidden + 1} features`}
						onclick={() => (app.expandedFeatures = !app.expandedFeatures)}
					>{app.expandedFeatures ? '‹' : `… ${hidden}`}</button>
				</th>
			{/if}
			<th>y</th>
			<th>ŷ</th>
			<th></th>
		</tr>
	</thead>
	<tbody>
		{#each app.rowLines as line (line.kind === 'row' ? line.row : line.kind === 'gap' ? `gap-${line.side}` : 'border')}
			{#if line.kind === 'gap'}
				<tr class="gap" class:test={line.side === 'test'}>
					<td colspan={columns}>
						<button aria-expanded={line.expanded} onclick={() => app.toggleGap(line.side)}>
							{line.expanded ? '▴ hide' : '▾'} {line.count} {line.expanded ? '' : 'more '}{line.side} rows
						</button>
					</td>
				</tr>
			{:else if line.kind === 'border'}
					<tr class="border">
						<td colspan={columns}>
							<div
								class="handle"
								data-split-handle
								role="slider"
								tabindex="0"
								aria-orientation="vertical"
								aria-label="Train/test split"
								title="Drag to move the split. Every class keeps at least one train row."
								aria-valuemin={app.minTrainSize}
								aria-valuemax={app.rows.length - (app.dataset?.task === 'regression' ? 2 : 1)}
								aria-valuenow={app.trainSize}
								aria-valuetext={`${app.trainSize} train rows, ${app.rows.length - app.trainSize} test rows`}
								onpointerdown={startDrag}
								onkeydown={key}
							>
								<span class="count" data-testid="split">{app.trainSize} train · {app.rows.length - app.trainSize} test</span>
							</div>
						</td>
					</tr>
			{:else}
				{@const r = line.row}
				<tr class:test={r >= app.trainSize} onpointerenter={() => (app.hover = r)} onpointerleave={() => (app.hover = null)}>
					<td class="index">
						<button
							class="focus"
							class:pinned={app.result !== null && r === app.focus}
							aria-label="Pin row {nr(r)}"
							aria-pressed={app.pinned === r}
							title="Pin this row in the forward pass"
							onclick={() => app.pick(r)}
						>{nr(r)}</button>
					</td>
					{#each features as c}<td class="num">{format(app.rows[r][c])}</td>{/each}
					{#if hidden > 0 && !app.expandedFeatures}<td class="more muted">…</td>{:else if hidden > 0}<td></td>{/if}
					{#if regression}
						<td class="label target" class:muted={r >= app.trainSize} title={r >= app.trainSize ? 'Only used for R² and RMSE' : ''}>
							<span class="swatch" style:background={app.targetScale.color(app.labels[r], theme.dark)}></span>{formatTarget(app.labels[r])}
						</td>
						<td class="label pred target" title={pred && r >= app.result!.trainSize && r < app.result!.rows ? intervalNote(r) : ''}>
							{#if pred && r >= app.result!.trainSize && r < app.result!.rows}
								{@const v = at(pred, r, 0)}
								<span class="swatch" style:background={app.targetScale.color(v, theme.dark)}></span>{formatTarget(v)}
							{/if}
						</td>
					{:else}
					<td class="label" class:muted={r >= app.trainSize} title={r >= app.trainSize ? 'Only used for the accuracy' : ''}>
						<span class="swatch" style:background={classColor(app.labels[r], theme.dark)}></span>{dataset.class_names[app.labels[r]]}
					</td>
					<td class="label pred">
						{#if pred && r >= app.result!.trainSize && r < app.result!.rows}
							{@const k = at(pred, r, 0)}
							<span class="swatch" style:background={classColor(k, theme.dark)}></span>{dataset.class_names[k]}
						{/if}
					</td>
					{/if}
					<td class="check">
						{#if !regression && pred && r >= app.result!.trainSize && r < app.result!.rows && at(pred, r, 0) !== app.labels[r]}
							<span class="wrong" title="Wrong prediction" aria-label="wrong prediction">✗</span>
						{/if}
					</td>
				</tr>
			{/if}
		{/each}
	</tbody>
</table>

<style>
	.muted {
		color: var(--muted);
	}
	.target {
		font-variant-numeric: tabular-nums;
	}
	table {
		border-collapse: collapse;
		font-size: 12px;
		font-variant-numeric: tabular-nums;
	}
	thead tr {
		height: var(--head-h);
	}
	th {
		vertical-align: bottom;
		text-align: left;
		font-weight: 500;
		color: var(--muted);
		padding: 2px 4px;
		max-width: 64px;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	td {
		height: var(--row-h);
		padding: 0 4px;
		white-space: nowrap;
	}
	.num {
		text-align: right;
	}
	.more button,
	.gap button {
		all: unset;
		cursor: pointer;
		color: var(--muted);
	}
	.more button:hover,
	.gap button:hover {
		color: var(--text);
	}
	.more button:focus-visible,
	.gap button:focus-visible,
	.focus:focus-visible {
		outline: 2px solid var(--accent);
	}
	.gap td {
		font-size: 11px;
	}
	.border td {
		height: var(--split-h);
		padding: 0;
	}
	.handle {
		height: var(--split-h);
		display: flex;
		align-items: center;
		justify-content: center;
		cursor: row-resize;
		touch-action: none;
		background: linear-gradient(var(--accent), var(--accent)) center / 100% 2px no-repeat;
	}
	.handle:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 1px;
	}
	.count {
		font-size: 10px;
		background: var(--bg);
		color: var(--accent);
		padding: 0 6px;
		border-radius: 8px;
		border: 1px solid var(--accent);
		line-height: 12px;
	}
	.index .focus {
		all: unset;
		cursor: pointer;
		color: var(--muted);
		white-space: nowrap;
	}
	.index .focus.pinned {
		color: var(--text);
		font-weight: 600;
	}
	.index .focus.pinned::before {
		content: '▸';
	}
	.swatch {
		display: inline-block;
		width: 8px;
		height: 8px;
		border-radius: 2px;
		margin-right: 4px;
	}
	.wrong {
		color: var(--danger);
	}
	.feature {
		all: unset;
		cursor: pointer;
		max-width: 100%;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.feature:hover,
	.feature:focus-visible {
		color: var(--accent);
	}
	th.in-cell {
		box-shadow: inset 0 -2px 0 var(--accent);
	}
</style>
