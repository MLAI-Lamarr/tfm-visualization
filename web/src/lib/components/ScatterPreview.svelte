<script lang="ts">
	// The formula creator's preview: a dataset's first sample as a scatter plot of two features
	// (#lib/viz/Scatter.svelte), with a legend of the class counts. Regression: points colored by the
	// target (one feature: the feature against the target). Input data only: no model output.
	import type { Dataset } from '#lib/types.ts';
	import { classColor, gradient } from '#lib/viz/colors.ts';
	import { formatTarget, targetScale } from '#lib/viz/target.ts';
	import Scatter from '#lib/viz/Scatter.svelte';
	import { theme } from '#lib/viz/theme.svelte.ts';

	let { dataset, x, y }: { dataset: Dataset; x: number; y: number } = $props();

	const sample = $derived(dataset.samples[0]);
	const regression = $derived(dataset.task === 'regression');
	const scale = $derived(targetScale(sample.labels));
	/** one feature (regression): plot it against the target */
	const againstTarget = $derived(regression && dataset.feature_names.length === 1);
	const rows = $derived(againstTarget ? sample.rows.map((r, i) => [r[0], sample.labels[i]]) : sample.rows);
	const names = $derived(againstTarget ? [dataset.feature_names[0], 'y'] : dataset.feature_names);
	const px = $derived(againstTarget ? 0 : x);
	const py = $derived(againstTarget ? 1 : y);
	const trainSize = $derived(dataset.train_size);
	const missing = $derived(rows.filter((r) => !Number.isFinite(r[px]) || !Number.isFinite(r[py])).length);
	const counts = $derived(
		dataset.class_names.map((_, c) => ({
			train: sample.labels.filter((l, r) => l === c && r < trainSize).length,
			test: sample.labels.filter((l, r) => l === c && r >= trainSize).length
		}))
	);
</script>

<figure class="scatter" data-testid="scatter">
	{#if regression}
		<Scatter {rows} labels={sample.labels} {trainSize} x={px} y={py} featureNames={names} classNames={[]}
			color={(r) => scale.color(sample.labels[r], theme.dark)} name={(r) => `y = ${formatTarget(sample.labels[r])}`} />
	{:else}
		<Scatter rows={sample.rows} labels={sample.labels} {trainSize} {x} {y} featureNames={dataset.feature_names}
			classNames={dataset.class_names} />
	{/if}
	<figcaption>
		{#if regression}
			<div class="legend" data-testid="target-range">
				<span>{formatTarget(scale.lo)}</span>
				<span class="bar" style:background={gradient('sequential', theme.dark)}></span>
				<span>{formatTarget(scale.hi)}</span>
				<span class="muted">target · {trainSize} train · {sample.rows.length - trainSize} test</span>
			</div>
		{:else}
		<ul class="legend" data-testid="class-counts">
			{#each dataset.class_names as name, c}
				<li>
					<span class="swatch" style:background={classColor(c, theme.dark)}></span>{name}
					<span class="muted">{counts[c].train} train · {counts[c].test} test</span>
				</li>
			{/each}
		</ul>
		{/if}
		<div class="muted">
			Sample 1 · ● train ○ test{missing ? ` · ${missing} rows with a missing value not shown` : ''}
		</div>
	</figcaption>
</figure>

<style>
	.scatter {
		margin: 0;
	}
	.legend {
		display: flex;
		flex-wrap: wrap;
		gap: 4px 14px;
		margin: 6px 0 2px;
		padding: 0;
		list-style: none;
		font-size: 12px;
	}
	div.legend {
		align-items: center;
		font-variant-numeric: tabular-nums;
	}
	.bar {
		width: 120px;
		height: 10px;
		border-radius: 2px;
	}
	.legend li {
		display: flex;
		align-items: center;
		gap: 5px;
	}
	.swatch {
		width: 10px;
		height: 10px;
		border-radius: 50%;
	}
	.muted {
		color: var(--muted);
		font-size: 12px;
	}
</style>
