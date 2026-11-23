<script lang="ts">
	import Flow from '#lib/components/Flow.svelte';
	import FormulaDialog from '#lib/components/FormulaDialog.svelte';
	import ImportDialog from '#lib/components/ImportDialog.svelte';
	import LayerNavigator from '#lib/components/LayerNavigator.svelte';
	import PlotDialog from '#lib/components/PlotDialog.svelte';
	import RunBar from '#lib/components/RunBar.svelte';
	import SampleControls from '#lib/components/SampleControls.svelte';
	import { layoutStyle } from '#lib/layout.ts';
	import { App } from '#lib/state/app.svelte.ts';
	import type { Task } from '#lib/types.ts';
	import Tooltip from '#lib/viz/Tooltip.svelte';

	const TASK_TITLES: Record<Task, string> = { classification: 'Classification', regression: 'Regression' };

	const app = new App();
	app.init();

	// a CSV file dropped anywhere on the page opens the import dialog with it
	const hasFiles = (e: DragEvent) => !!e.dataTransfer?.types.includes('Files');
	function dragover(e: DragEvent) {
		if (hasFiles(e) && !app.importing && !app.creating) e.preventDefault();
	}
	function drop(e: DragEvent) {
		const file = e.dataTransfer?.files[0];
		if (!file || app.importing || app.creating) return;
		e.preventDefault();
		app.importing = { file };
	}
</script>

<svelte:window ondragover={dragover} ondrop={drop} />

<header>
	<h1>TFM Explainer</h1>
	{#if app.models.length > 0}
		<label class="model">
			Task
			<select data-testid="task" value={app.task} onchange={(e) => app.selectTask(e.currentTarget.value as Task)}>
				{#each app.tasks as task (task)}<option value={task}>{TASK_TITLES[task]}</option>{/each}
			</select>
		</label>
		<label class="model">
			Model
			<select data-testid="model" value={app.manifest?.model} onchange={(e) => app.selectModel(e.currentTarget.value)}>
				{#each app.taskModels as model (model.name)}<option value={model.name}>{model.title}</option>{/each}
			</select>
		</label>
	{/if}
	{#if app.dataset}<span class="dataset">{app.dataset.title}</span>{/if}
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
<ImportDialog {app} />
<FormulaDialog {app} />
<PlotDialog {app} />
<Tooltip />

<style>
	header {
		display: flex;
		align-items: baseline;
		gap: 12px;
		padding: 12px 16px;
		border-bottom: 1px solid var(--border);
	}
	/* in the Lamarr Institute's colors: purple, magenta, blue as in its logo */
	h1 {
		font-size: 24px;
		font-weight: 700;
		letter-spacing: 0.01em;
		margin: 0;
		background: linear-gradient(90deg, var(--lamarr-purple), var(--lamarr-magenta) 45%, var(--lamarr-blue));
		-webkit-background-clip: text;
		background-clip: text;
		color: transparent;
	}
	.model {
		display: flex;
		align-items: baseline;
		gap: 6px;
		color: var(--muted);
	}
	.dataset {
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
