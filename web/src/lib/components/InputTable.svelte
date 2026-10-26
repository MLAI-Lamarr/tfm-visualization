<script lang="ts">
	// The input rows, read-only: BORDER_ROWS on each side of the train/test border, the rest
	// collapsed into expandable lines; the first feature, the others collapsed into "…"; the label
	// y and, for test rows, the prediction ŷ. Drag the border (or use the arrow keys on it) to
	// move the split.
	import type { App } from '#lib/state/app.svelte.ts';
	import { at } from '#lib/tensor.ts';
	import { classColor } from '#lib/viz/colors.ts';
	import { theme } from '#lib/viz/theme.svelte.ts';

	let { app }: { app: App } = $props();

	const dataset = $derived(app.dataset!);
	const features = $derived(app.expandedFeatures ? dataset.feature_names.map((_, c) => c) : [0]);
	const hidden = $derived(dataset.feature_names.length - 1);
	const columns = $derived(features.length + (hidden > 0 ? 1 : 0) + 4);
	// Predictions only while they belong to the shown input
	const pred = $derived(app.stale ? undefined : app.result?.outputs[app.manifest!.view.final.pred]);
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

	function key(e: KeyboardEvent) {
		if (e.key in STEPS) {
			e.preventDefault();
			app.setTrainSize(app.trainSize + STEPS[e.key]);
		}
	}

	function toggle(side: 'train' | 'test') {
		if (side === 'train') app.expandedTrain = !app.expandedTrain;
		else app.expandedTest = !app.expandedTest;
	}
</script>

<svelte:window onpointermove={moveDrag} onpointerup={() => (drag = null)} onpointercancel={() => (drag = null)} />

<div class="source">
	<label>
		Dataset
		<select value={dataset.name} onchange={(e) => app.selectDataset(e.currentTarget.value)}>
			{#each app.datasets as name}<option value={name}>{name}</option>{/each}
		</select>
	</label>
	<button onclick={() => app.resample()}>Resample</button>
	<span class="muted" data-testid="sample">sample {app.sample + 1} / {dataset.samples.length}</span>
</div>

<table>
	<thead>
		<tr>
			<th class="index">#</th>
			{#each features as c}<th class="num" title={dataset.feature_names[c]}>{dataset.feature_names[c]}</th>{/each}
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
		{#each app.rowLines as line (line.kind === 'row' ? line.row : `gap-${line.side}`)}
			{#if line.kind === 'gap'}
				<tr class="gap" class:test={line.side === 'test'}>
					<td colspan={columns}>
						<button aria-expanded={line.expanded} onclick={() => toggle(line.side)}>
							{line.expanded ? '▴ hide' : '▾'} {line.count} {line.expanded ? '' : 'more '}{line.side} rows
						</button>
					</td>
				</tr>
			{:else}
				{@const r = line.row}
				{#if r === app.trainSize}
					<tr class="border">
						<td colspan={columns}>
							<div
								class="handle"
								role="slider"
								tabindex="0"
								aria-orientation="vertical"
								aria-label="Train/test split"
								aria-valuemin={1}
								aria-valuemax={app.rows.length - 1}
								aria-valuenow={app.trainSize}
								aria-valuetext={`${app.trainSize} train rows, ${app.rows.length - app.trainSize} test rows`}
								onpointerdown={startDrag}
								onkeydown={key}
							>
								<span class="count" data-testid="split">{app.trainSize} train · {app.rows.length - app.trainSize} test</span>
							</div>
						</td>
					</tr>
				{/if}
				<tr class:test={r >= app.trainSize}>
					<td class="index">
						<button
							class="focus"
							aria-label="Focus this row in the forward pass"
							title="Focus this row in the forward pass"
							onclick={() => app.pick(r)}
							disabled={!app.result || r >= app.result.rows}
						>
							{r}{#if app.result && r === app.focusTrain}<span class="mark">tr</span>{/if}{#if app.result && r === app.focusTest}<span class="mark">te</span>{/if}
						</button>
					</td>
					{#each features as c}<td class="num">{format(app.rows[r][c])}</td>{/each}
					{#if hidden > 0 && !app.expandedFeatures}<td class="more muted">…</td>{:else if hidden > 0}<td></td>{/if}
					<td class="label" class:muted={r >= app.trainSize} title={r >= app.trainSize ? 'Only used for the accuracy' : ''}>
						<span class="swatch" style:background={classColor(app.labels[r], theme.dark)}></span>{dataset.class_names[app.labels[r]]}
					</td>
					<td class="label pred">
						{#if pred && r >= app.result!.trainSize && r < app.result!.rows}
							{@const k = at(pred, r, 0)}
							<span class="swatch" style:background={classColor(k, theme.dark)}></span>{dataset.class_names[k]}
						{/if}
					</td>
					<td class="check">
						{#if pred && r >= app.result!.trainSize && r < app.result!.rows && at(pred, r, 0) !== app.labels[r]}
							<span class="wrong" title="Wrong prediction" aria-label="wrong prediction">✗</span>
						{/if}
					</td>
				</tr>
			{/if}
		{/each}
	</tbody>
</table>

<style>
	.source {
		display: flex;
		align-items: center;
		gap: 10px;
		margin-bottom: 8px;
	}
	.source label {
		display: flex;
		gap: 6px;
		align-items: center;
	}
	.muted {
		color: var(--muted);
	}
	table {
		border-collapse: collapse;
		font-size: 12px;
		font-variant-numeric: tabular-nums;
	}
	th {
		text-align: left;
		font-weight: 500;
		color: var(--muted);
		padding: 2px 6px;
		max-width: 72px;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	td {
		height: var(--row-h);
		padding: 0 6px;
		white-space: nowrap;
	}
	.num {
		text-align: right;
	}
	tr.test {
		background: var(--test-bg);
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
	.mark {
		margin-left: 3px;
		font-size: 9px;
		color: var(--text);
		border: 1px solid var(--text);
		border-radius: 3px;
		padding: 0 2px;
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
</style>
