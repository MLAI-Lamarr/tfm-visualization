<script lang="ts">
	// Logit-lens summary: per layer, the probe's class probabilities for the pinned row (stacked
	// column) and the probe's test accuracy; the final decoder last. Regression: per layer the row's ŷ
	// with its 10–90% interval on one value axis, the true target as a dashed line, and test R². Click a layer to show it in
	// the flow.
	import { nr } from '#lib/numbering.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { at } from '#lib/tensor.ts';
	import ClassLegend from '#lib/viz/ClassLegend.svelte';
	import { classColor } from '#lib/viz/colors.ts';
	import { theme } from '#lib/viz/theme.svelte.ts';
	import { TRAIN_ROW_NOTE } from '#lib/renderers/props.ts';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';
	import { decoders, lensWords, logitLens, type Decoder } from '#lib/structure.ts';
	import { formatR2, formatTarget } from '#lib/viz/target.ts';

	let { app }: { app: App } = $props();

	const H = 56;
	const structure = $derived(app.manifest!.structure);
	const outputs = $derived(app.result!.outputs);
	const classes = $derived(app.dataset!.class_names);
	const row = $derived(app.focus);
	const label = $derived(app.labels[row]);
	const train = $derived(row < app.result!.trainSize);

	const lens = $derived(logitLens(structure));
	const words = $derived(lensWords(structure));
	const columns = $derived(
		decoders(structure, outputs).map((d) => ({ ...d, name: d.layer === null ? 'Out' : `L${nr(d.layer)}` }))
	);
	type Column = Decoder & { name: string };
	const regression = $derived(columns[0]?.task === 'regression');
	// regression: one value axis over the row's intervals, predictions and true target (display only)
	const domain = $derived.by(() => {
		const values = [label];
		for (const c of columns) if (c.task === 'regression') values.push(at(c.lower, row, 0), at(c.upper, row, 0), at(c.pred, row, 0));
		const finite = values.filter((v) => Number.isFinite(v));
		const lo = Math.min(...finite);
		const hi = Math.max(...finite);
		const pad = (hi - lo) * 0.08 || 0.5;
		return [lo - pad, hi + pad];
	});
	const vy = (v: number) => 2 + (1 - (v - domain[0]) / (domain[1] - domain[0])) * (H - 4);
	const segments = (column: Column) => {
		if (column.task !== 'classification') return [];
		const probs = column.probs;
		let y = H;
		return classes.map((_, k) => {
			const h = at(probs, row, 0, k) * H;
			y -= h;
			return { k, y, h };
		});
	};
	const rowLabel = $derived(`${row < app.result!.trainSize ? 'train' : 'test'} row ${nr(row)}`);
	const pct = (v: number) => (Number.isNaN(v) ? '–' : `${(100 * v).toFixed(0)}%`);

	function describe(column: Column) {
		const head = `${column.layer === null ? 'Final decoder' : `${words.noun[0].toUpperCase()}${words.noun.slice(1)} of layer ${nr(column.layer)}`}, ${rowLabel}`;
		if (column.task === 'regression') {
			return [
				head,
				...(train
					? [TRAIN_ROW_NOTE]
					: [
							`ŷ = ${formatTarget(at(column.pred, row, 0))}`,
							`10–90%: [${formatTarget(at(column.lower, row, 0))}, ${formatTarget(at(column.upper, row, 0))}]`
						]),
				`test R² ${formatR2(column.r2)} · RMSE ${formatTarget(column.rmse)}`
			];
		}
		return [
			head,
			...(train ? [TRAIN_ROW_NOTE] : classes.map((name, k) => `${name}: ${(100 * at(column.probs, row, 0, k)).toFixed(1)}%`)),
			`test accuracy: ${pct(column.accuracy)}`
		];
	}
</script>

<div class="navigator">
	<div class="caption" data-testid="accuracy-caption">
		<strong>Logit lens</strong>
		<span>
			{rowLabel[0].toUpperCase() + rowLabel.slice(1)}{regression ? ` (true value: ${formatTarget(label)})` : label >= 0 ? ` (true class: ${classes[label]})` : ''}:
			{train ? `its label is part of the input, so the decoders make no prediction for it. Pin a test row to see one.`
				: `what each layer's ${words.noun} predicts.`} Click a column to show that layer.
			{#if structure.logit_lens?.source === 'final_head'}
				<span data-testid="lens-source">Each lens is {words.what('l')}.</span>
			{/if}
		</span>
	</div>
	<div class="row">
		<div class="columns" role="group" aria-label="Layers">
			{#each columns as column}
				<button
					class="column"
					class:selected={!!lens && column.layer === app.layerOf(lens.section)}
					class:final={column.layer === null}
					disabled={column.layer === null}
					aria-label={column.layer === null ? 'Final prediction' : `Layer ${nr(column.layer)}`}
					onclick={() => column.layer !== null && lens && app.setLayer(lens.section, column.layer)}
					onpointermove={(e) => tooltip.show(e, describe(column))}
					onpointerleave={() => tooltip.hide()}
				>
					<svg viewBox="0 0 16 {H}" width="16" height={H} aria-hidden="true">
						{#if train}
							<rect class="train" x="0.5" y="0.5" width="15" height={H - 1} rx="2" />
						{:else if column.task === 'regression'}
							{@const v = at(column.pred, row, 0)}
							<rect class="band" x="3" y={vy(at(column.upper, row, 0))} width="10" rx="2"
								height={Math.max(1, vy(at(column.lower, row, 0)) - vy(at(column.upper, row, 0)))} />
							{#if Number.isFinite(label)}
								<line class="truth" x1="0" x2="16" y1={vy(label)} y2={vy(label)} />
							{/if}
							<circle cx="8" cy={vy(v)} r="3.5" fill={app.targetScale.color(v, theme.dark)} class="dot" />
						{:else}
							{#each segments(column) as s}
								<rect x="0" y={s.y} width="16" height={Math.max(s.h - 1, 0)} rx="2"
									fill={classColor(s.k, theme.dark)} />
							{/each}
						{/if}
					</svg>
					<span class="name">{column.name}</span>
					<span class="acc">{column.task === 'classification' ? pct(column.accuracy) : formatR2(column.r2)}</span>
				</button>
			{/each}
		</div>
	</div>
	{#if regression}
		<div class="note">Band: 10–90% interval · dot: ŷ · dashed: true value. Bottom row: {words.noun} R² on the labelled test rows.</div>
	{:else}
		<ClassLegend names={classes} />
		<div class="note">Bottom row: {words.noun} accuracy on the labelled test rows.</div>
	{/if}
</div>

<style>
	.navigator {
		background: var(--surface);
		border: 1px solid var(--border);
		border-radius: 8px;
		padding: 10px 12px;
	}
	.caption {
		display: flex;
		gap: 8px;
		flex-wrap: wrap;
		font-size: 13px;
		margin-bottom: 8px;
	}
	.caption span {
		color: var(--muted);
	}
	.row {
		display: flex;
		align-items: center;
		gap: 8px;
		flex-wrap: wrap;
	}
	.columns {
		display: flex;
		gap: 4px;
		overflow-x: auto;
	}
	.column {
		all: unset;
		cursor: pointer;
		display: grid;
		justify-items: center;
		gap: 2px;
		padding: 4px 3px;
		border-radius: 6px;
		border: 1.5px solid transparent;
		font-size: 11px;
		font-variant-numeric: tabular-nums;
	}
	.column:hover {
		background: var(--hover);
	}
	.column.selected {
		border-color: var(--accent);
	}
	.column.final {
		cursor: default;
		border-left: 1px solid var(--border);
		border-radius: 0 6px 6px 0;
		margin-left: 4px;
		padding-left: 8px;
	}
	.column:focus-visible {
		outline: 2px solid var(--accent);
	}
	.train {
		fill: var(--band-hover);
		stroke: var(--axis);
		stroke-dasharray: 3 2;
	}
	.name {
		font-weight: 600;
	}
	.band {
		fill: var(--series-1);
		opacity: 0.3;
	}
	.truth {
		stroke: var(--text);
		stroke-width: 1px;
		stroke-dasharray: 2 2;
	}
	.dot {
		stroke: var(--surface);
		stroke-width: 1px;
	}
	.acc {
		color: var(--muted);
	}
	.note {
		font-size: 11px;
		color: var(--muted);
		margin-top: 2px;
	}
</style>
