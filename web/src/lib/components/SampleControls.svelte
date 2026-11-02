<script lang="ts">
	// Which input: the dataset preset (real datasets, then synthetic ones with their label rule)
	// and its pre-drawn sample.
	import type { App } from '#lib/state/app.svelte.ts';
	import type { DatasetGroup } from '#lib/types.ts';

	let { app }: { app: App } = $props();

	const dataset = $derived(app.dataset!);
	const GROUPS: { group: DatasetGroup; label: string }[] = [
		{ group: 'real', label: 'Real' },
		{ group: 'synthetic', label: 'Synthetic' }
	];
	const groups = $derived(
		GROUPS.map((g) => ({ ...g, entries: app.datasets.filter((d) => d.group === g.group) })).filter((g) => g.entries.length)
	);
	// the synthetic features' definitions, e.g. "x1 = uniform(-1, 1)", as the formula's tooltip
	const definitions = $derived(
		Array.isArray(dataset.spec.features)
			? (dataset.spec.features as { name: string; value: string }[]).map((f) => `${f.name} = ${f.value}`).join('\n')
			: ''
	);
</script>

<div class="source">
	<label title={dataset.description}>
		Dataset
		<select value={dataset.name} onchange={(e) => app.selectDataset(e.currentTarget.value)} data-testid="dataset">
			{#each groups as g}
				<optgroup label={g.label}>
					{#each g.entries as d}<option value={d.name}>{d.title}</option>{/each}
				</optgroup>
			{/each}
		</select>
	</label>
	{#if dataset.formula}
		<code class="formula" title={definitions} data-testid="formula">{dataset.formula}</code>
	{/if}
	<button onclick={() => app.resample()}>Resample</button>
	<span class="muted" data-testid="sample">sample {app.sample + 1} / {dataset.samples.length}</span>
</div>

<style>
	.source {
		display: flex;
		align-items: center;
		gap: 10px;
	}
	label {
		display: flex;
		gap: 6px;
		align-items: center;
	}
	.formula {
		font-family: var(--mono);
		color: var(--muted);
	}
	.muted {
		color: var(--muted);
	}
</style>
