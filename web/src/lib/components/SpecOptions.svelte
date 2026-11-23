<script lang="ts">
	// The sampling options of a dataset dialog (import and formula creator): rows, train rows and
	// balanced classes, then under "More options" label noise, extra missing cells, the number of
	// samples and the seed. Empty number fields mean the default, shown as their placeholder. Regression
	// has no classes: no balanced classes, no label noise.
	import type { OptionValues } from '#lib/datasets/options.ts';
	import { MAX_ROWS } from '#lib/datasets/spec.ts';

	let {
		options = $bindable(),
		defaults,
		regression = false
	}: { options: OptionValues; defaults: { rows?: number; trainSize?: number }; regression?: boolean } = $props();

	const number = (v: string): number | '' => (v.trim() === '' ? '' : Number(v));
	const percent = (v: number) => `${Math.round(v * 100)} %`;
</script>

<div class="form">
	<label>Rows <input type="number" min="2" max={MAX_ROWS} placeholder={defaults.rows?.toString() ?? ''} value={options.rows}
		oninput={(e) => (options.rows = number(e.currentTarget.value))} /></label>
	<label>Train rows <input type="number" min={regression ? 2 : 1} placeholder={defaults.trainSize?.toString() ?? ''} value={options.trainSize}
		oninput={(e) => (options.trainSize = number(e.currentTarget.value))} /></label>
	{#if !regression}
		<label class="check"><input type="checkbox" bind:checked={options.balanced} /> Balanced classes</label>
	{/if}
</div>
<details>
	<summary>More options</summary>
	<div class="form">
		{#if !regression}
			<label>Label noise <input type="range" min="0" max="0.5" step="0.05" bind:value={options.labelNoise} /> {percent(options.labelNoise)}</label>
		{/if}
		<label>Extra missing <input type="range" min="0" max="0.5" step="0.05" bind:value={options.missing} /> {percent(options.missing)}</label>
		<label>Samples <input type="number" min="1" placeholder="20" value={options.samples}
			oninput={(e) => (options.samples = number(e.currentTarget.value))} /></label>
		<label>Seed <input type="number" min="0" placeholder="0" value={options.seed}
			oninput={(e) => (options.seed = number(e.currentTarget.value))} /></label>
	</div>
</details>

<style>
	.form {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 10px 18px;
		margin-top: 12px;
	}
	label {
		display: flex;
		align-items: center;
		gap: 6px;
	}
	input[type='number'] {
		width: 6em;
	}
	details {
		margin-top: 10px;
	}
</style>
