<script lang="ts">
	// The plot dialog's regression view: the latest run's rows over the model's predictions. Two or more
	// features: a scatter of two chosen features, each point filled by its true target, over a heatmap
	// of ŷ at every grid point on the same color scale (the other features held like the classification
	// regions: the pinned row's values, else the train medians). One feature: the feature against the
	// target, with the predicted curve ŷ and its 10–90% band along the feature. The grid runs as test
	// rows next to the train rows (#lib/state/surface.svelte.ts); a layer pager shows a lens' predictions.
	import { untrack } from 'svelte';
	import { nr } from '#lib/numbering.ts';
	import { LINE_RES, REGION_PAD, REGION_RES, extent, gridRows, lineRows, sliceValues } from '#lib/regions.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { Surface, type SurfaceRequest } from '#lib/state/surface.svelte.ts';
	import { decoderNames, lensWords, logitLens } from '#lib/structure.ts';
	import { at } from '#lib/tensor.ts';
	import { gradient } from '#lib/viz/colors.ts';
	import Scatter from '#lib/viz/Scatter.svelte';
	import { formatR2, formatTarget, targetScale } from '#lib/viz/target.ts';
	import { theme } from '#lib/viz/theme.svelte.ts';

	let { app }: { app: App } = $props();

	const W = 560;
	const H = 440;

	const surface = untrack(() => new Surface(app)); // app never changes

	let xPick = $state(0);
	let yPick = $state(1);
	let layer = $state<number | null>(null);

	const result = $derived(app.result!);
	const features = $derived(result.dataset.feature_names);
	const oneFeature = $derived(features.length === 1);
	const x = $derived(Math.min(xPick, features.length - 1));
	const yWanted = $derived(Math.min(yPick, features.length - 1));
	const y = $derived(yWanted === x ? (x === 0 ? 1 : 0) : yWanted);

	function pickAxis(axis: 'x' | 'y', value: number) {
		if (axis === 'x') {
			if (value === y) yPick = x;
			xPick = value;
		} else {
			if (value === x) xPick = y;
			yPick = value;
		}
	}

	const structure = $derived(app.manifest!.structure);
	const lens = $derived(logitLens(structure));
	const words = $derived(lensWords(structure));
	const shownLayer = $derived(layer !== null && lens && layer < lens.count ? layer : null);
	const names = $derived(decoderNames(structure).find((d) => d.layer === shownLayer)!.names);

	const input = $derived(result.input);
	const t = $derived(result.trainSize);
	const rows = $derived(input.features);
	const targets = $derived(input.labels);
	/** one color scale for the targets and ŷ (display only) */
	const scale = $derived(targetScale(targets));
	const pinned = $derived(app.pinned !== null && app.pinned < rows.length ? app.pinned : null);
	const xDomain = $derived(extent(rows.map((r) => r[x]), REGION_PAD));
	const yDomain = $derived(extent(rows.map((r) => r[y]), REGION_PAD));
	const slice = $derived(features.length > 1 ? sliceValues(rows, t, pinned) : null);

	const predOf = (r: number) => at(result.outputs[names.pred], r, 0);
	const r2 = $derived(at(result.outputs[names.r2], 0));
	const rmse = $derived(at(result.outputs[names.rmse], 0));
	const details = (r: number) =>
		r < t
			? ['its target is part of the input: no prediction']
			: [`ŷ = ${formatTarget(predOf(r))}`, `10–90%: [${formatTarget(at(result.outputs[names.lower], r, 0))}, ${formatTarget(at(result.outputs[names.upper], r, 0))}]`];
	const missing = $derived(
		rows.filter((r) => !Number.isFinite(r[x]) || (!oneFeature && !Number.isFinite(r[y]))).length
	);

	// recompute when what the background shows changes (only while the dialog is open)
	let lastKey = '';
	const request = $derived.by((): (SurfaceRequest & { key: string }) | null => {
		if (!app.plotting) return null;
		const base = slice?.map((s) => s.value) ?? [0];
		const held = base.filter((_, f) => f !== x && (oneFeature || f !== y));
		const key = JSON.stringify([app.manifest?.model, app.resultVersion, x, oneFeature ? -1 : y, names.pred, held]);
		return oneFeature
			? { key, input, grid: lineRows(base, x, xDomain), outputs: [names.pred, names.lower, names.upper] }
			: { key, input, grid: gridRows(base, x, y, xDomain, yDomain), outputs: [names.pred] };
	});
	$effect(() => {
		const next = request;
		untrack(() => {
			if (!next) {
				lastKey = '';
				surface.cancel();
			} else if (next.key !== lastKey) {
				lastKey = next.key;
				void surface.compute(next);
			}
		});
	});
	const values = $derived(surface.values);

	/** ŷ per grid point as one canvas pixel (gy = 0 at the bottom) */
	function paint(canvas: HTMLCanvasElement, data: { pred: Float32Array | undefined; dark: boolean; scale: typeof scale }) {
		const draw = ({ pred, dark, scale }: typeof data) => {
			const ctx = canvas.getContext('2d');
			if (!ctx || !pred) return;
			const image = ctx.createImageData(REGION_RES, REGION_RES);
			for (let i = 0; i < pred.length; i++) {
				if (Number.isNaN(pred[i])) continue;
				const [r, g, b] = scale.color(pred[i], dark).match(/\d+/g)!.map(Number);
				const gx = i % REGION_RES;
				const gy = Math.floor(i / REGION_RES);
				const o = ((REGION_RES - 1 - gy) * REGION_RES + gx) * 4;
				[image.data[o], image.data[o + 1], image.data[o + 2], image.data[o + 3]] = [r, g, b, 150];
			}
			ctx.putImageData(image, 0, 0);
		};
		draw(data);
		return { update: draw };
	}

	// one feature: the feature against the target, with the curve along the line
	const lineX = $derived(Array.from({ length: LINE_RES }, (_, i) => xDomain[0] + ((i + 0.5) * (xDomain[1] - xDomain[0])) / LINE_RES));
	const curveRows = $derived(rows.map((r, i) => [r[x], targets[i]]));
	const curveDomain = $derived.by((): [number, number] => {
		const all = [...targets];
		for (const name of [names.lower, names.upper]) for (const v of values[name] ?? []) all.push(v);
		for (let r = t; r < rows.length; r++) all.push(predOf(r));
		return extent(all, 0.05);
	});
	function band(sx: (v: number) => number, sy: (v: number) => number): string {
		const lower = values[names.lower];
		const upper = values[names.upper];
		if (!lower || !upper) return '';
		const ok = lineX.map((_, i) => Number.isFinite(lower[i]) && Number.isFinite(upper[i]));
		const top = lineX.flatMap((v, i) => (ok[i] ? [`${sx(v)},${sy(upper[i])}`] : []));
		const bottom = lineX.flatMap((v, i) => (ok[i] ? [`${sx(v)},${sy(lower[i])}`] : [])).reverse();
		return [...top, ...bottom].join(' ');
	}
	function curve(sx: (v: number) => number, sy: (v: number) => number): string {
		const pred = values[names.pred];
		return pred ? lineX.flatMap((v, i) => (Number.isFinite(pred[i]) ? [`${sx(v)},${sy(pred[i])}`] : [])).join(' ') : '';
	}

	function sliceNote(): string {
		if (!slice || features.length <= 2) return '';
		const held = slice
			.map((s, f) => ({ ...s, f }))
			.filter((s) => s.f !== x && s.f !== y)
			.map((s) => `${features[s.f]} = ${Number.isFinite(s.value) ? +s.value.toFixed(3) : 'missing'}${pinned !== null && s.from === 'median' ? ' (median)' : ''}`);
		return `${pinned === null ? 'The other features are held at their train medians' : `The other features are held at row ${nr(pinned)}'s values`}: ${held.join(', ')}.`;
	}
</script>

<div class="controls">
	{#if !oneFeature}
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
	{/if}
	{#if lens}
		<div class="layers" role="group" aria-label="Decoder">
			{#each Array.from({ length: lens.count }, (_, l) => l) as l}
				<button class:selected={shownLayer === l} onclick={() => (layer = l)} title="Layer {nr(l)}'s {words.noun}">L{nr(l)}</button>
			{/each}
			<button class:selected={shownLayer === null} onclick={() => (layer = null)} title="The final prediction">Out</button>
		</div>
	{/if}
</div>
<p class="muted caption" data-testid="plot-caption">
	{shownLayer === null ? 'Final prediction' : `Layer ${nr(shownLayer)}'s ${words.noun}`} · test R² {formatR2(r2)} · RMSE {formatTarget(rmse)}
	{#if surface.busy}· computing {surface.done} / {surface.total}…{/if}
</p>

{#if oneFeature}
	<Scatter rows={curveRows} labels={targets} trainSize={t} x={0} y={1} featureNames={[features[0], 'y']} classNames={[]}
		width={W} height={H} xDomain={xDomain} yDomain={curveDomain} {details} pinned={app.pinned} onpick={(r) => app.pick(r)}
		color={(r) => scale.color(targets[r], theme.dark)} name={(r) => `y = ${formatTarget(targets[r])}`}>
		{#snippet marks({ sx, sy })}
			<polygon class="band" points={band(sx, sy)} data-testid="plot-band" />
			<polyline class="curve" points={curve(sx, sy)} data-testid="plot-curve" data-done={surface.done} data-total={surface.total} />
		{/snippet}
	</Scatter>
	<p class="muted">
		● train ○ test, filled by the true target · line: ŷ along {features[0]} · band: the 10–90% interval. Click a point
		to pin its row.
		{#if missing}{missing} rows with a missing value are not shown.{/if}
	</p>
{:else}
	<Scatter {rows} labels={targets} trainSize={t} {x} {y} featureNames={features} classNames={[]} width={W} height={H}
		{xDomain} {yDomain} {details} pinned={app.pinned} onpick={(r) => app.pick(r)}
		color={(r) => scale.color(targets[r], theme.dark)} name={(r) => `y = ${formatTarget(targets[r])}`}>
		{#snippet background(area)}
			<canvas class="regions" width={REGION_RES} height={REGION_RES} data-testid="regions"
				data-done={surface.done} data-total={surface.total}
				style:left="{area.left}px" style:top="{area.top}px" style:width="{area.width}px" style:height="{area.height}px"
				use:paint={{ pred: values[names.pred], dark: theme.dark, scale }}></canvas>
		{/snippet}
	</Scatter>
	<p class="muted">
		● train ○ test, filled by the true target · background: ŷ at each point, on the same scale. Click a point to pin
		its row.
		{#if missing}{missing} rows with a missing value on an axis are not shown.{/if}
	</p>
	{#if sliceNote()}<p class="muted" data-testid="plot-slice">{sliceNote()}</p>{/if}
{/if}
<div class="legend" data-testid="target-legend">
	<span>{formatTarget(scale.lo)}</span>
	<span class="bar" style:background={gradient('sequential', theme.dark)}></span>
	<span>{formatTarget(scale.hi)}</span>
	<span class="muted">target y (points) and ŷ</span>
</div>
{#if app.stale}<p class="muted">The input changed since the last run: the plot shows that run.</p>{/if}
{#if surface.error}<p class="error">Could not compute the predictions: {surface.error}</p>{/if}

<style>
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
	.band {
		fill: var(--series-1);
		opacity: 0.22;
	}
	.curve {
		fill: none;
		stroke: var(--text);
		stroke-width: 2;
	}
	.legend {
		display: flex;
		align-items: center;
		gap: 6px;
		font-size: 12px;
		font-variant-numeric: tabular-nums;
	}
	.bar {
		width: 140px;
		height: 10px;
		border-radius: 2px;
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
