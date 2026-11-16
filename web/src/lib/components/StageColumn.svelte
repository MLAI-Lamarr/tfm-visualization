<script lang="ts">
	// One stage of the flow: its title (click = enlarge) over its renderer's row-aligned column. A
	// cell or token stage shows every cell side by side (CellColumns) under a header per cell.
	import { CELL_KINDS } from '#lib/renderers/cells.ts';
	import CellColumns from '#lib/renderers/CellColumns.svelte';
	import { RENDERERS } from '#lib/renderers/index.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { fill } from '#lib/tensor.ts';
	import type { Section, Stage } from '#lib/types.ts';
	import { residualInput, shapeKind } from '#lib/structure.ts';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';
	import CellHeader from './CellHeader.svelte';
	import { renderContext } from './context.ts';

	let { app, section, stage }: { app: App; section: Section; stage: Stage } = $props();

	const kind = $derived(shapeKind(app.manifest!.structure, section, stage));
	const cellular = $derived(!!app.cells && CELL_KINDS.has(kind));
	const Renderer = $derived(cellular ? CellColumns : RENDERERS[stage.kind]);
	const tensor = $derived(app.result!.outputs[fill(stage.output, app.layerOf(section))]);
</script>

<div class="column stage" class:cellular style:--cell-header-h="20px" data-col={stage.id} data-stage={stage.id}>
	<button
		class="title"
		aria-label="{stage.title} (click to enlarge)"
		onpointerenter={(e) => tooltip.show(e, [stage.title, 'click to enlarge'], stage.formula)}
		onpointermove={(e) => tooltip.show(e, [stage.title, 'click to enlarge'], stage.formula)}
		onpointerleave={() => tooltip.hide()}
		onclick={() => (app.expanded = { section: section.id, stage: stage.id })}
	>
		<span class="text">{#if residualInput(stage)}<span class="plus" aria-hidden="true">⊕</span>{/if}{stage.title}</span>
	</button>
	{#if cellular}<CellHeader {app} {kind} {tensor} />{/if}
	<Renderer {tensor} {stage} ctx={renderContext(app, false, 1, section, true)} />
</div>

<style>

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
	/* a cell column's title leaves room for the header of its cells */
	.cellular .title {
		height: calc(var(--head-h) - var(--cell-header-h));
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
