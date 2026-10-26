<script lang="ts">
	// Layer pager and logit lens: per layer, the probe's class probabilities for the focused test
	// row (stacked column) and the probe's test accuracy; the final decoder last. Click a layer
	// to show it below.
	import type { App } from '#lib/state/app.svelte.ts';
	import { at, fill } from '#lib/tensor.ts';
	import ClassLegend from '#lib/viz/ClassLegend.svelte';
	import { classColor } from '#lib/viz/colors.ts';
	import { theme } from '#lib/viz/theme.svelte.ts';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';

	let { app }: { app: App } = $props();

	const H = 56;
	const view = $derived(app.manifest!.view);
	const outputs = $derived(app.result!.outputs);
	const classes = $derived(app.dataset!.class_names);
	const row = $derived(app.focusTest);
	const label = $derived(app.labels[row]);

	const columns = $derived([
		...Array.from({ length: view.layers.count }, (_, l) => ({
			layer: l as number | null,
			name: `L${l}`,
			probs: outputs[fill(view.layers.probs, l)],
			accuracy: at(outputs[fill(view.layers.accuracy, l)], 0)
		})),
		{ layer: null, name: 'Out', probs: outputs[view.final.probs], accuracy: at(outputs[view.final.accuracy], 0) }
	]);

	const segments = (probs: (typeof columns)[number]['probs']) => {
		let y = H;
		return classes.map((_, k) => {
			const h = at(probs, row, 0, k) * H;
			y -= h;
			return { k, y, h };
		});
	};
	const pct = (v: number) => (Number.isNaN(v) ? '–' : `${(100 * v).toFixed(0)}%`);

	function describe(column: (typeof columns)[number]) {
		return [
			`${column.layer === null ? 'Final decoder' : `Probe of layer ${column.layer}`}, test row ${row}`,
			...classes.map((name, k) => `${name}: ${(100 * at(column.probs, row, 0, k)).toFixed(1)}%`),
			`test accuracy: ${pct(column.accuracy)}`
		];
	}
</script>

<div class="navigator">
	<div class="caption" data-testid="accuracy-caption">
		<strong>Logit lens</strong>
		<span>
			Test row {row}{label >= 0 ? ` (true class: ${classes[label]})` : ''}: what each layer's probe predicts.
			Click a column to show that layer.
		</span>
	</div>
	<div class="row">
		<button class="step" aria-label="Previous layer" disabled={app.layer === 0} onclick={() => (app.layer -= 1)}>‹</button>
		<div class="columns" role="group" aria-label="Layers">
			{#each columns as column}
				<button
					class="column"
					class:selected={column.layer === app.layer}
					class:final={column.layer === null}
					disabled={column.layer === null}
					aria-label={column.layer === null ? 'Final prediction' : `Layer ${column.layer}`}
					onclick={() => column.layer !== null && (app.layer = column.layer)}
					onpointermove={(e) => tooltip.show(e, describe(column))}
					onpointerleave={() => tooltip.hide()}
				>
					<svg viewBox="0 0 16 {H}" width="16" height={H} aria-hidden="true">
						{#each segments(column.probs) as s}
							<rect x="0" y={s.y} width="16" height={Math.max(s.h - 1, 0)} rx="2"
								fill={classColor(s.k, theme.dark)} />
						{/each}
					</svg>
					<span class="name">{column.name}</span>
					<span class="acc">{pct(column.accuracy)}</span>
				</button>
			{/each}
		</div>
		<button class="step" aria-label="Next layer" disabled={app.layer === view.layers.count - 1}
			onclick={() => (app.layer += 1)}>›</button>
		<span class="layer" data-testid="layer">Layer {app.layer} / {view.layers.count - 1}</span>
	</div>
	<ClassLegend names={classes} />
	<div class="note">Bottom row: probe accuracy on the labelled test rows.</div>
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
	.name {
		font-weight: 600;
	}
	.acc {
		color: var(--muted);
	}
	.layer {
		font-weight: 600;
		font-variant-numeric: tabular-nums;
		margin-left: 8px;
	}
	.note {
		font-size: 11px;
		color: var(--muted);
		margin-top: 2px;
	}
</style>
