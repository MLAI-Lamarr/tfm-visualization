<script lang="ts">
	// One stage of the flow: its title (click = enlarge) over its renderer's row-aligned column.
	import { drawable, RENDERERS } from '#lib/renderers/index.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { fill } from '#lib/tensor.ts';
	import type { Section, Stage } from '#lib/types.ts';
	import { residualInput } from '#lib/structure.ts';
	import { renderContext } from './context.ts';

	let { app, section, stage }: { app: App; section: Section; stage: Stage } = $props();

	const Renderer = $derived(RENDERERS[stage.kind]);
	const tensor = $derived(app.result!.outputs[fill(stage.output, app.layerOf(section))]);
</script>

<div class="column stage" data-col={stage.id} data-stage={stage.id}>
	<button
		class="title"
		title="{stage.title}{stage.formula ? `: ${stage.formula}` : ''} (click to enlarge)"
		onclick={() => (app.expanded = { section: section.id, stage: stage.id })}
	>
		<span class="text">{#if residualInput(stage)}<span class="plus" aria-hidden="true">⊕</span>{/if}{stage.title}</span>
	</button>
	{#if drawable(stage, tensor.dims)}
		<Renderer {tensor} {stage} ctx={renderContext(app, false, 1, section, true)} />
	{:else}
		<div class="undrawn" title="{stage.title}: tensor {tensor.dims.join(' × ')}, no view for this kind yet">
			not drawn yet
		</div>
	{/if}
</div>

<style>
	.undrawn {
		width: 64px;
		padding-top: 8px;
		font-size: 9.5px;
		color: var(--muted);
		text-align: right;
	}
	.column {
		display: flex;
		flex-direction: column;
		align-items: flex-end;
		min-width: 44px;
	}
	.title {
		all: unset;
		box-sizing: border-box;
		/* the renderer sets the column's width, not the title */
		contain: inline-size;
		align-self: stretch;
		min-width: 24px;
		height: var(--head-h);
		display: flex;
		align-items: flex-end;
		padding-bottom: 3px;
		font-size: 9.5px;
		line-height: 1.15;
		color: var(--muted);
		cursor: pointer;
	}
	.text {
		/* stage titles are short; a long word may overflow into the gap */
		line-height: 1.2;
		white-space: normal;
	}
	.title:hover,
	.title:focus-visible {
		color: var(--accent);
	}
	.title:focus-visible {
		outline: 2px solid var(--accent);
	}
	.plus {
		color: var(--text);
		margin-right: 2px;
	}
</style>
