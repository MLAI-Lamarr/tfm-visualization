<script lang="ts">
	// The formula creator's preview: a dataset's first sample as a scatter plot of two features
	// (#lib/viz/Scatter.svelte), with a legend of the class counts. Input data only: no model output.
	import type { Dataset } from '#lib/types.ts';
	import { classColor } from '#lib/viz/colors.ts';
	import Scatter from '#lib/viz/Scatter.svelte';
	import { theme } from '#lib/viz/theme.svelte.ts';

	let { dataset, x, y }: { dataset: Dataset; x: number; y: number } = $props();

	const sample = $derived(dataset.samples[0]);
	const trainSize = $derived(dataset.train_size);
	const missing = $derived(sample.rows.filter((r) => !Number.isFinite(r[x]) || !Number.isFinite(r[y])).length);
	const counts = $derived(
		dataset.class_names.map((_, c) => ({
			train: sample.labels.filter((l, r) => l === c && r < trainSize).length,
			test: sample.labels.filter((l, r) => l === c && r >= trainSize).length
		}))
	);
</script>

<figure class="scatter" data-testid="scatter">
	<Scatter rows={sample.rows} labels={sample.labels} {trainSize} {x} {y} featureNames={dataset.feature_names}
		classNames={dataset.class_names} />
	<figcaption>
		<ul class="legend" data-testid="class-counts">
			{#each dataset.class_names as name, c}
				<li>
					<span class="swatch" style:background={classColor(c, theme.dark)}></span>{name}
					<span class="muted">{counts[c].train} train · {counts[c].test} test</span>
				</li>
			{/each}
		</ul>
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
