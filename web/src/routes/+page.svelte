<script lang="ts">
	import Flow from '#lib/components/Flow.svelte';
	import FormulaDialog from '#lib/components/FormulaDialog.svelte';
	import ImportDialog from '#lib/components/ImportDialog.svelte';
	import LayerNavigator from '#lib/components/LayerNavigator.svelte';
	import LicensesDialog from '#lib/components/LicensesDialog.svelte';
	import PlotDialog from '#lib/components/PlotDialog.svelte';
	import RunBar from '#lib/components/RunBar.svelte';
	import SampleControls from '#lib/components/SampleControls.svelte';
	import TourOverlay from '#lib/components/TourOverlay.svelte';
	import { layoutStyle } from '#lib/layout.ts';
	import { App } from '#lib/state/app.svelte.ts';
	import { Tour } from '#lib/tour/tour.svelte.ts';
	import type { Task } from '#lib/types.ts';
	import Tooltip from '#lib/viz/Tooltip.svelte';

	const TASK_TITLES: Record<Task, string> = { classification: 'Classification', regression: 'Regression' };

	const app = new App();
	app.init();
	const tour = new Tour(app);
	let licenses = $state(false);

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
		<label class="model" data-tour="task">
			Task
			<select data-testid="task" value={app.task} onchange={(e) => app.selectTask(e.currentTarget.value as Task)}>
				{#each app.tasks as task (task)}<option value={task}>{TASK_TITLES[task]}</option>{/each}
			</select>
		</label>
		<label class="model" data-tour="model">
			Model
			<select data-testid="model" value={app.manifest?.model} onchange={(e) => app.selectModel(e.currentTarget.value)}>
				{#each app.taskModels as model (model.name)}<option value={model.name}>{model.title}</option>{/each}
			</select>
		</label>
	{/if}
	{#if app.dataset}<span class="dataset">{app.dataset.title}</span>{/if}
	<button class="tour" onclick={() => tour.start()} disabled={!app.manifest || tour.active} data-testid="tour-start"
		title="Step through the forward pass, from choosing a task to the prediction">Guided tour</button>
</header>

<main style={layoutStyle}>
	<div class="controls">
		{#if app.dataset}<SampleControls {app} />{/if}
		<RunBar {app} />
	</div>
	{#if app.dataset && app.manifest}
		<Flow {app} />
		<!-- the logit-lens summary gives the predictions away: the tour shows it with the wrap-up -->
		{#if app.result && (!tour.active || tour.step.kind === 'wrapup')}<div class="summary"><LayerNavigator {app} /></div>{/if}
	{/if}
</main>
<footer>
	<button class="link" onclick={() => (licenses = true)} data-testid="licenses">Models &amp; licenses</button>
	<span>·</span>
	<a href="https://github.com/MLAI-Lamarr/tfm-visualization" target="_blank" rel="noopener">Source on GitHub</a>
</footer>
<ImportDialog {app} />
<FormulaDialog {app} />
<PlotDialog {app} />
<TourOverlay {app} {tour} />
<LicensesDialog {app} bind:open={licenses} />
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
	.tour {
		margin-left: auto;
		align-self: center;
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
	footer {
		display: flex;
		gap: 8px;
		padding: 8px 16px 16px;
		color: var(--muted);
		font-size: 12px;
	}
	.link {
		border: none;
		background: none;
		padding: 0;
		color: inherit;
		font: inherit;
		text-decoration: underline;
		cursor: pointer;
	}
	footer a {
		color: inherit;
	}
</style>
