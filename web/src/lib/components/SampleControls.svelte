<script lang="ts">
	// Which input: the dataset preset and its pre-drawn sample.
	import type { App } from '#lib/state/app.svelte.ts';

	let { app }: { app: App } = $props();

	const dataset = $derived(app.dataset!);
</script>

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
	.muted {
		color: var(--muted);
	}
</style>
