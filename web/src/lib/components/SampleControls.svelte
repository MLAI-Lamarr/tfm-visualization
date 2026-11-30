<script lang="ts">
	// Which input: the dataset preset (real datasets, synthetic ones with their label rule, then
	// the CSV files imported and the datasets created in this browser) and its pre-drawn sample.
	// Import CSV opens the import dialog, New dataset the formula creator; a dataset stored in the
	// browser can be edited (in the dialog that made it) or removed. Plot opens the plot dialog
	// (the rows and the model's decision regions over two features).
	import type { App } from '#lib/state/app.svelte.ts';
	import { storedRef } from '#lib/datasets/spec.ts';
	import type { DatasetGroup } from '#lib/types.ts';

	let { app }: { app: App } = $props();

	const dataset = $derived(app.dataset!);
	const GROUPS: { group: DatasetGroup; label: string }[] = [
		{ group: 'real', label: 'Real' },
		{ group: 'synthetic', label: 'Synthetic' },
		{ group: 'imported', label: 'Imported' },
		{ group: 'created', label: 'Created' }
	];
	const stored = $derived(storedRef(dataset.name));

	async function edit() {
		const record = await app.currentStored();
		if (record?.kind === 'imported') app.importing = { edit: record };
		else if (record?.kind === 'created') app.creating = { edit: record };
	}

	function remove() {
		if (stored && confirm(`Remove the dataset “${dataset.title}” from this browser?`)) {
			void app.removeStored(stored.id);
		}
	}
	const groups = $derived(
		GROUPS.map((g) => ({ ...g, entries: app.taskDatasets.filter((d) => d.group === g.group) })).filter((g) => g.entries.length)
	);
	// the synthetic features' definitions, e.g. "x1 = uniform(-1, 1)", as the formula's tooltip
	const definitions = $derived(
		Array.isArray(dataset.spec.features)
			? (dataset.spec.features as { name: string; value: string }[]).map((f) => `${f.name} = ${f.value}`).join('\n')
			: ''
	);
</script>

<div class="source">
	<label title={dataset.description} data-tour="dataset">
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
	<button onclick={() => (app.importing = {})}>Import CSV</button>
	<button onclick={() => (app.creating = {})}>New dataset</button>
	{#if stored}
		<button onclick={edit}>Edit</button>
		<button onclick={remove}>Remove</button>
	{/if}
	<button onclick={() => app.resample()}>Resample</button>
	<button onclick={() => (app.plotting = true)} disabled={dataset.task !== 'regression' && dataset.feature_names.length < 2}
		data-testid="plot"
		title={dataset.task === 'regression' ? 'The rows over the predicted target (a curve for one feature)'
			: dataset.feature_names.length < 2 ? 'The plot needs at least two features' : 'The rows and the decision regions in a plot of two features'}>
		Plot
	</button>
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
