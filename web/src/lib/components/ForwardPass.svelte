<script lang="ts">
	// Interim view: every section and stage of the view spec, for one layer, with the generic
	// renderers. Layer pager, head stack and the flow layout replace this in the next step.
	import { RENDERERS } from '#lib/renderers/index.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { at, fill } from '#lib/tensor.ts';

	let { app }: { app: App } = $props();

	const view = $derived(app.manifest!.view);
	const outputs = $derived(app.result!.outputs);
	const layer = 0;
	const percent = (name: string) => `${(100 * at(outputs[name], 0)).toFixed(0)}%`;
</script>

<div class="accuracy" data-testid="accuracy">
	<span>Test accuracy: <strong>{percent(view.final.accuracy)}</strong></span>
	<span class="per-layer">
		{#each { length: view.layers.count } as _, l}
			<span title={`probe of layer ${l}`}>L{l} {percent(fill(view.layers.accuracy, l))}</span>
		{/each}
	</span>
</div>

{#each view.sections as section}
	<section>
		<h2>{section.title}{section.per_layer ? ` ${layer}` : ''}</h2>
		<div class="stages">
			{#each section.stages as stage}
				{@const Renderer = RENDERERS[stage.renderer]}
				<div class="stage">
					<div class="title">{stage.title}</div>
					<div class="formula">{stage.formula}</div>
					<Renderer
						tensor={outputs[fill(stage.output, layer)]}
						{stage}
						trainSize={app.result!.trainSize}
						classNames={app.dataset!.class_names}
					/>
				</div>
			{/each}
		</div>
	</section>
{/each}

<style>
	.accuracy {
		display: flex;
		flex-wrap: wrap;
		gap: 12px;
		margin-bottom: 16px;
	}
	.per-layer {
		display: flex;
		flex-wrap: wrap;
		gap: 8px;
		color: var(--muted);
		font-size: 12px;
		font-variant-numeric: tabular-nums;
	}
	h2 {
		font-size: 15px;
		font-weight: 600;
		margin: 16px 0 8px;
	}
	.stages {
		display: grid;
		grid-template-columns: repeat(auto-fill, minmax(180px, 1fr));
		gap: 10px;
	}
	.stage {
		border: 1px solid var(--border);
		border-radius: 6px;
		padding: 8px;
		background: var(--surface);
	}
	.title {
		font-weight: 500;
	}
	.formula {
		font: 12px var(--mono);
		color: var(--muted);
		margin-bottom: 6px;
	}
</style>
