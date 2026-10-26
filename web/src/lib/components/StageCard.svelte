<script lang="ts">
	import { RENDERERS } from '#lib/renderers/index.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { fill } from '#lib/tensor.ts';
	import type { Section, Stage } from '#lib/types.ts';
	import { renderContext } from './context.ts';

	let { app, section, stage }: { app: App; section: Section; stage: Stage } = $props();

	const Renderer = $derived(RENDERERS[stage.renderer]);
	const tensor = $derived(app.result!.outputs[fill(stage.output, app.layer)]);
</script>

<article class="stage" data-stage={stage.id}>
	<header>
		<button class="title" onclick={() => (app.expanded = { section: section.id, stage: stage.id })}
			title="Enlarge">
			{stage.title}
			<span class="enlarge" aria-hidden="true">⤢</span>
		</button>
	</header>
	{#if stage.formula}<div class="formula">{stage.formula}</div>{/if}
	<div class="body"><Renderer {tensor} {stage} ctx={renderContext(app, false)} /></div>
</article>

<style>
	.stage {
		background: var(--surface);
		border: 1px solid var(--border);
		border-radius: 8px;
		padding: 8px 10px 8px 22px;
		min-width: 0;
	}
	.title {
		all: unset;
		cursor: pointer;
		font-weight: 600;
		font-size: 13px;
		display: flex;
		gap: 6px;
		align-items: center;
	}
	.title:hover .enlarge,
	.title:focus-visible .enlarge {
		color: var(--accent);
	}
	.title:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
		border-radius: 3px;
	}
	.enlarge {
		color: var(--muted);
		font-weight: 400;
	}
	.formula {
		font: 11px var(--mono);
		color: var(--muted);
		margin: 2px 0 6px;
		max-width: 160px;
	}
	.body {
		display: grid;
		gap: 4px;
	}
</style>
