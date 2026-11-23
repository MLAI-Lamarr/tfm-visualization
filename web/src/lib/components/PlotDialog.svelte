<script lang="ts">
	// The plot dialog: the latest run's rows as a scatter plot of two chosen features and the model's
	// decision regions behind them: the grid of #lib/regions.ts run as test rows next to the train
	// rows (#lib/state/regions.svelte.ts), each grid cell in its predicted class's color, fainter the
	// less sure. With more than two features the others are held at the pinned row's values (the
	// train median without a pin or where its value is missing). A layer pager shows a probe's (or
	// lens') regions instead of the final prediction. Points: true class, train filled, test hollow,
	// misclassified test rows crossed; a click pins the row. Regression models: RegressionPlot.
	import { untrack } from 'svelte';
	import { nr } from '#lib/numbering.ts';
	import { REGION_PAD, REGION_RES, extent, gridRows, sliceValues } from '#lib/regions.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { Regions, type RegionRequest } from '#lib/state/regions.svelte.ts';
	import { decoderNames, lensWords, logitLens, taskOf } from '#lib/structure.ts';
	import { at } from '#lib/tensor.ts';
	import ClassLegend from '#lib/viz/ClassLegend.svelte';
	import { classColor } from '#lib/viz/colors.ts';
	import Scatter from '#lib/viz/Scatter.svelte';
	import RegressionPlot from './RegressionPlot.svelte';
	import { theme } from '#lib/viz/theme.svelte.ts';

	let { app }: { app: App } = $props();

	const W = 560;
	const H = 440;

	let dialog: HTMLDialogElement;
	$effect(() => {
		if (app.plotting && !dialog.open) dialog.showModal();
		else if (!app.plotting && dialog.open) dialog.close();
	});

	const regions = untrack(() => new Regions(app)); // app never changes

	// the chosen axes and decoder (null = the final prediction)
	let xPick = $state(0);
	let yPick = $state(1);
	let layer = $state<number | null>(null);

	const result = $derived(app.result);
	const dataset = $derived(result?.dataset ?? null);
	const features = $derived(dataset?.feature_names ?? []);
	const classes = $derived(dataset?.class_names ?? []);
	const x = $derived(Math.min(xPick, Math.max(features.length - 1, 0)));
	const yWanted = $derived(Math.min(yPick, features.length - 1));
	const y = $derived(yWanted === x ? (x === 0 ? 1 : 0) : yWanted);

	function pickAxis(axis: 'x' | 'y', value: number) {
		// choosing the other axis' feature swaps the two
		if (axis === 'x') {
			if (value === y) yPick = x;
			xPick = value;
		} else {
			if (value === x) xPick = y;
			yPick = value;
		}
	}

	const structure = $derived(app.manifest?.structure);
	const regression = $derived(structure?.task === 'regression');
	const lens = $derived(structure ? logitLens(structure) : null);
	const words = $derived(structure ? lensWords(structure) : null);
	const shownLayer = $derived(layer !== null && lens && layer < lens.count ? layer : null);
	// the shown decoder's class outputs (the plot shows classifiers; regression has no Plot yet)
	const decoder = $derived(
		structure && taskOf(structure) === 'classification'
			? decoderNames(structure).find((d) => d.layer === shownLayer)?.names
			: undefined
	);
	const probsName = $derived(decoder?.probs);
	const accuracyName = $derived(decoder?.accuracy);

	const input = $derived(result?.input);
	const t = $derived(result?.trainSize ?? 0);
	const rows = $derived(input?.features ?? []);
	const labels = $derived(input?.labels ?? []);
	const pinned = $derived(app.pinned !== null && app.pinned < rows.length ? app.pinned : null);
	const xDomain = $derived(extent(rows.map((r) => r[x]), REGION_PAD));
	const yDomain = $derived(extent(rows.map((r) => r[y]), REGION_PAD));
	/** the off-axis features' values; the pinned row matters only with more than two features */
	const slice = $derived(input && features.length > 2 ? sliceValues(rows, t, pinned) : null);

	// the main run's predictions for the points: the graph's for the final decoder, a probe's largest
	// probability otherwise (display only, as in ReadoutView)
	function predicted(row: number): number {
		const outputs = result!.outputs;
		if (shownLayer === null) return at(outputs[structure!.final.pred], row, 0);
		const probs = outputs[probsName!];
		let best = 0;
		for (let k = 1; k < classes.length; k++) if (at(probs, row, 0, k) > at(probs, row, 0, best)) best = k;
		return best;
	}
	const wrong = (row: number) => labels[row] >= 0 && predicted(row) !== labels[row];
	const pct = (v: number) => (Number.isNaN(v) ? '–' : `${(100 * v).toFixed(0)}%`);
	function details(row: number): string[] {
		if (row < t) return ['its label is part of the input: no prediction'];
		const k = predicted(row);
		return [`predicted: ${classes[k]} (${pct(at(result!.outputs[probsName!], row, 0, k))})`];
	}
	const accuracy = $derived(result && accuracyName ? at(result.outputs[accuracyName], 0) : NaN);
	const missing = $derived(rows.filter((r) => !Number.isFinite(r[x]) || !Number.isFinite(r[y])).length);

	// recompute the regions when what they show changes (and only while the dialog is open)
	let lastKey = '';
	const request = $derived.by((): (RegionRequest & { key: string }) | null => {
		if (!app.plotting || !input || !structure || !probsName || features.length < 2) return null;
		const base = slice?.map((s) => s.value) ?? input.features[0].map(() => 0);
		const key = JSON.stringify([app.manifest?.model, app.resultVersion, x, y, probsName,
			base.filter((_, f) => f !== x && f !== y)]);
		return {
			key,
			input,
			grid: gridRows(base, x, y, xDomain, yDomain),
			probs: probsName,
			pred: shownLayer === null ? structure.final.pred : null
		};
	});
	$effect(() => {
		const next = request;
		untrack(() => {
			if (!next) {
				lastKey = '';
				regions.cancel();
			} else if (next.key !== lastKey) {
				lastKey = next.key;
				void regions.compute(next);
			}
		});
	});

	/** the regions as one canvas pixel per grid point (gy = 0 at the bottom) */
	function paint(canvas: HTMLCanvasElement, data: { pred: Int16Array; confidence: Float32Array; dark: boolean; k: number }) {
		const draw = ({ pred, confidence, dark, k }: typeof data) => {
			const ctx = canvas.getContext('2d');
			if (!ctx) return;
			const image = ctx.createImageData(REGION_RES, REGION_RES);
			const rgb = Array.from({ length: Math.max(k, 1) }, (_, c) => {
				const n = parseInt(classColor(c, dark).slice(1), 16);
				return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
			});
			for (let i = 0; i < pred.length; i++) {
				const c = pred[i];
				if (c < 0) continue;
				const gx = i % REGION_RES;
				const gy = Math.floor(i / REGION_RES);
				const o = ((REGION_RES - 1 - gy) * REGION_RES + gx) * 4;
				// chance level → faint, certain → strong
				const sure = k > 1 ? Math.min(Math.max((confidence[i] - 1 / k) / (1 - 1 / k), 0), 1) : 1;
				[image.data[o], image.data[o + 1], image.data[o + 2]] = rgb[c] ?? [137, 135, 129];
				image.data[o + 3] = Math.round(255 * (0.06 + 0.34 * sure));
			}
			ctx.putImageData(image, 0, 0);
		};
		draw(data);
		return { update: draw };
	}

	function sliceNote(): string {
		if (!slice) return '';
		const held = slice
			.map((s, f) => ({ ...s, f }))
			.filter((s) => s.f !== x && s.f !== y)
			.map((s) => `${features[s.f]} = ${Number.isFinite(s.value) ? +s.value.toFixed(3) : 'missing'}${pinned !== null && s.from === 'median' ? ' (median)' : ''}`);
		return `${pinned === null ? 'The other features are held at their train medians' : `The other features are held at row ${nr(pinned)}'s values`}: ${held.join(', ')}.`;
	}
</script>

<dialog bind:this={dialog} onclose={() => (app.plotting = false)} aria-labelledby="plot-title" data-testid="plot-dialog">
	<header>
		<h2 id="plot-title">{regression ? 'Dataset and predictions' : 'Dataset and decision regions'}</h2>
		<button class="close" aria-label="Close" onclick={() => dialog.close()}>✕</button>
	</header>
	{#if !result || !dataset}
		<p class="muted">Waiting for the first run…</p>
	{:else if regression}
		{#if app.plotting}<RegressionPlot {app} />{/if}
	{:else if features.length < 2}
		<p class="muted">The plot needs at least two features.</p>
	{:else}
		<div class="controls">
			<label>
				x
				<select value={x} onchange={(e) => pickAxis('x', +e.currentTarget.value)} data-testid="plot-x">
					{#each features as name, f}<option value={f}>{name}</option>{/each}
				</select>
			</label>
			<label>
				y
				<select value={y} onchange={(e) => pickAxis('y', +e.currentTarget.value)} data-testid="plot-y">
					{#each features as name, f}<option value={f}>{name}</option>{/each}
				</select>
			</label>
			{#if lens}
				<div class="layers" role="group" aria-label="Decoder">
					{#each Array.from({ length: lens.count }, (_, l) => l) as l}
						<button class:selected={shownLayer === l} onclick={() => (layer = l)}
							title="Layer {nr(l)}'s {words?.noun}">L{nr(l)}</button>
					{/each}
					<button class:selected={shownLayer === null} onclick={() => (layer = null)} title="The final prediction">Out</button>
				</div>
			{/if}
		</div>
		<p class="muted caption" data-testid="plot-caption">
			{shownLayer === null ? 'Final prediction' : `Layer ${nr(shownLayer)}'s ${words?.noun}`} · test accuracy {pct(accuracy)}
			{#if regions.busy}· computing regions {regions.done} / {regions.total}…{/if}
		</p>
		<Scatter {rows} {labels} trainSize={t} {x} {y} featureNames={features} classNames={classes} width={W} height={H}
			{xDomain} {yDomain} {wrong} {details} pinned={app.pinned} onpick={(r) => app.pick(r)}>
			{#snippet background(area)}
				<canvas class="regions" width={REGION_RES} height={REGION_RES} data-testid="regions"
					data-done={regions.done} data-total={regions.total}
					style:left="{area.left}px" style:top="{area.top}px" style:width="{area.width}px" style:height="{area.height}px"
					use:paint={{ pred: regions.pred, confidence: regions.confidence, dark: theme.dark, k: classes.length }}></canvas>
			{/snippet}
		</Scatter>
		<ClassLegend names={classes} />
		<p class="muted">
			● train ○ test · ✕ misclassified · background: the predicted class at each point, fainter where the
			model is less sure. Click a point to pin its row.
			{#if missing}{missing} rows with a missing value on an axis are not shown.{/if}
		</p>
		{#if slice}<p class="muted" data-testid="plot-slice">{sliceNote()}</p>{/if}
		{#if app.stale}<p class="muted">The input changed since the last run: the plot shows that run.</p>{/if}
		{#if regions.error}<p class="error">Could not compute the regions: {regions.error}</p>{/if}
	{/if}
</dialog>

<style>
	dialog {
		border: 1px solid var(--border);
		border-radius: 10px;
		background: var(--surface-raised);
		color: var(--text);
		padding: 16px 20px 20px;
		width: min(620px, calc(100vw - 32px));
		max-height: calc(100vh - 32px);
	}
	dialog::backdrop {
		background: rgb(0 0 0 / 0.4);
	}
	header {
		display: flex;
		align-items: flex-start;
	}
	h2 {
		flex: 1;
		margin: 0;
		font-size: 16px;
	}
	.close {
		border: none;
		background: none;
		color: var(--muted);
		font-size: 16px;
		cursor: pointer;
	}
	.controls {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 8px 16px;
		margin: 10px 0 4px;
	}
	label {
		display: flex;
		align-items: center;
		gap: 6px;
	}
	.layers {
		display: flex;
		flex-wrap: wrap;
		gap: 2px;
	}
	.layers button {
		padding: 1px 5px;
		font-size: 12px;
	}
	.layers .selected {
		background: var(--text);
		color: var(--surface-raised);
	}
	.caption {
		margin: 4px 0 8px;
	}
	.regions {
		position: absolute;
		image-rendering: pixelated;
	}
	.muted {
		color: var(--muted);
		font-size: 12px;
	}
	.error {
		color: var(--danger);
		font-size: 12px;
	}
</style>
