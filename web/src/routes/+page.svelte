<script lang="ts">
	import FlowView from '#lib/components/FlowView.svelte';
	import InputTable from '#lib/components/InputTable.svelte';
	import RunBar from '#lib/components/RunBar.svelte';
	import { App } from '#lib/state/app.svelte.ts';
	import Tooltip from '#lib/viz/Tooltip.svelte';

	const app = new App();
	app.init();
</script>

<header>
	<h1>TFM Explainer</h1>
	{#if app.manifest}<span class="model">{app.manifest.model} · {app.dataset?.name}</span>{/if}
</header>

<main>
	<div class="controls"><RunBar {app} /></div>
	{#if app.dataset && app.manifest}
		<div class="layout">
			<div class="input"><InputTable {app} /></div>
			<div class="output">
				{#if app.result}<FlowView {app} />{/if}
			</div>
		</div>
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
	.layout {
		display: grid;
		grid-template-columns: minmax(0, 520px) minmax(0, 1fr);
		gap: 24px;
	}
	@media (max-width: 900px) {
		.layout {
			grid-template-columns: minmax(0, 1fr);
		}
	}
</style>
