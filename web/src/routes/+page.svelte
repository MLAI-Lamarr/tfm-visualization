<script lang="ts">
	import Flow from '#lib/components/Flow.svelte';
	import LayerNavigator from '#lib/components/LayerNavigator.svelte';
	import RunBar from '#lib/components/RunBar.svelte';
	import SampleControls from '#lib/components/SampleControls.svelte';
	import { layoutStyle } from '#lib/layout.ts';
	import { App } from '#lib/state/app.svelte.ts';
	import Tooltip from '#lib/viz/Tooltip.svelte';

	const app = new App();
	app.init();
</script>

<header>
	<h1>TFM Explainer</h1>
	{#if app.manifest}<span class="model">{app.manifest.model} · {app.dataset?.name}</span>{/if}
</header>

<main style={layoutStyle}>
	<div class="controls">
		{#if app.dataset}<SampleControls {app} />{/if}
		<RunBar {app} />
	</div>
	{#if app.dataset && app.manifest}
		<Flow {app} />
		{#if app.result}<div class="summary"><LayerNavigator {app} /></div>{/if}
	{/if}
</main>
<Tooltip />

<style>
	header {
		display: flex;
		align-items: baseline;
		gap: 12px;
		padding: 12px 16px;
		border-bottom: 1px solid var(--border);
	}
	h1 {
		font-size: 18px;
		margin: 0;
	}
	.model {
		color: var(--muted);
	}
	main {
		padding: 8px 16px 32px;
	}
	.controls {
		display: flex;
		align-items: center;
		gap: 24px;
		margin-bottom: 8px;
	}
	.summary {
		margin-top: 16px;
		max-width: 720px;
	}
</style>
