<script lang="ts">
	// The enlarged view of one stage: the same renderer with room for every row and column.
	import { PER_HEAD, RENDERERS } from '#lib/renderers/index.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { fill } from '#lib/tensor.ts';
	import { renderContext } from './context.ts';

	let { app }: { app: App } = $props();

	let dialog: HTMLDialogElement;
	const view = $derived(app.manifest!.view);
	const section = $derived(view.sections.find((s) => s.id === app.expanded?.section));
	const stage = $derived(section?.stages.find((s) => s.id === app.expanded?.stage));
	const heads = $derived(view.layers.heads);

	$effect(() => {
		if (stage && !dialog.open) dialog.showModal();
		else if (!stage && dialog.open) dialog.close();
	});
</script>

<dialog bind:this={dialog} onclose={() => (app.expanded = null)} aria-labelledby="stage-dialog-title">
	{#if stage && section && app.result}
		{@const Renderer = RENDERERS[stage.renderer]}
		<header>
			<div>
				<h2 id="stage-dialog-title">
					{section.title}{section.per_layer ? ` ${app.layer}` : ''} · {stage.title}
				</h2>
				{#if stage.formula}<div class="formula">{stage.formula}</div>{/if}
			</div>
			{#if PER_HEAD.has(stage.renderer)}
				<div class="pager">
					<button aria-label="Previous head" disabled={app.head === 0} onclick={() => (app.head -= 1)}>‹</button>
					<span>Head {app.head} / {heads - 1}</span>
					<button aria-label="Next head" disabled={app.head === heads - 1} onclick={() => (app.head += 1)}>›</button>
				</div>
			{/if}
			<button class="close" aria-label="Close" onclick={() => dialog.close()}>✕</button>
		</header>
		<p class="hint">
			Hover a cell for its value. Click a row to focus it (tr = focused train row, te = focused test row);
			the line marks the split between train rows (above / left) and test rows.
		</p>
		<div class="body">
			<Renderer tensor={app.result.outputs[fill(stage.output, app.layer)]} {stage} ctx={renderContext(app, true)} />
		</div>
	{/if}
</dialog>

<style>
	dialog {
		border: 1px solid var(--border);
		border-radius: 10px;
		background: var(--surface-raised);
		color: var(--text);
		padding: 16px 20px 20px 32px;
		max-width: min(960px, calc(100vw - 32px));
		max-height: calc(100vh - 32px);
	}
	dialog::backdrop {
		background: rgb(0 0 0 / 0.4);
	}
	header {
		display: flex;
		align-items: flex-start;
		gap: 16px;
	}
	header > div:first-child {
		flex: 1;
	}
	h2 {
		margin: 0;
		font-size: 16px;
	}
	.formula {
		font: 12px var(--mono);
		color: var(--muted);
	}
	.pager {
		display: flex;
		gap: 6px;
		align-items: center;
		font-weight: 600;
	}
	.close {
		border: none;
		background: none;
		color: var(--muted);
		font-size: 16px;
		cursor: pointer;
	}
	.hint {
		font-size: 12px;
		color: var(--muted);
		margin: 6px 0 12px;
	}
	.body {
		display: grid;
		gap: 6px;
	}
</style>
