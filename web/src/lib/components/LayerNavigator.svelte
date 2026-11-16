<script lang="ts">
	// Logit-lens summary: per layer, the probe's class probabilities for the pinned row (stacked
	// column) and the probe's test accuracy; the final decoder last. Click a layer to show it in
	// the flow.
	import { nr } from '#lib/numbering.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { at, fill } from '#lib/tensor.ts';
	import ClassLegend from '#lib/viz/ClassLegend.svelte';
	import { classColor } from '#lib/viz/colors.ts';
	import { theme } from '#lib/viz/theme.svelte.ts';
	import { TRAIN_ROW_NOTE } from '#lib/renderers/props.ts';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';
	import { lensWords, logitLens } from '#lib/structure.ts';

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
	const columns = $derived([
		...Array.from({ length: lens?.count ?? 0 }, (_, l) => ({
			layer: l as number | null,
			name: `L${nr(l)}`,
			probs: outputs[fill(lens!.lens.probs, l)],
			accuracy: at(outputs[fill(lens!.lens.accuracy, l)], 0)
		})),
		{ layer: null, name: 'Out', probs: outputs[structure.final.probs], accuracy: at(outputs[structure.final.accuracy], 0) }
	]);

	const segments = (probs: (typeof columns)[number]['probs']) => {
		let y = H;
		return classes.map((_, k) => {
			const h = at(probs, row, 0, k) * H;
			y -= h;
			return { k, y, h };
		});
	};
	const rowLabel = $derived(`${row < app.result!.trainSize ? 'train' : 'test'} row ${nr(row)}`);
	const pct = (v: number) => (Number.isNaN(v) ? '–' : `${(100 * v).toFixed(0)}%`);

	function describe(column: (typeof columns)[number]) {
		return [
			`${column.layer === null ? 'Final decoder' : `Probe of layer ${nr(column.layer)}`}, ${rowLabel}`,
			...(train ? [TRAIN_ROW_NOTE] : classes.map((name, k) => `${name}: ${(100 * at(column.probs, row, 0, k)).toFixed(1)}%`)),
			`test accuracy: ${pct(column.accuracy)}`
		];
	}
</script>

<div class="navigator">
	<div class="caption" data-testid="accuracy-caption">
		<strong>Logit lens</strong>
		<span>
			{rowLabel[0].toUpperCase() + rowLabel.slice(1)}{label >= 0 ? ` (true class: ${classes[label]})` : ''}:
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
						{:else}
							{#each segments(column.probs) as s}
								<rect x="0" y={s.y} width="16" height={Math.max(s.h - 1, 0)} rx="2"
									fill={classColor(s.k, theme.dark)} />
							{/each}
						{/if}
					</svg>
					<span class="name">{column.name}</span>
					<span class="acc">{pct(column.accuracy)}</span>
				</button>
			{/each}
		</div>
	</div>
	<ClassLegend names={classes} />
	<div class="note">Bottom row: {words.noun} accuracy on the labelled test rows.</div>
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
	.acc {
		color: var(--muted);
	}
	.note {
		font-size: 11px;
		color: var(--muted);
		margin-top: 2px;
	}
</style>
