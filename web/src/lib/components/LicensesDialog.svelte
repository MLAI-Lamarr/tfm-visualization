<script lang="ts">
	// "Models & licenses": where each model's code and weights come from and under which licenses. The site
	// serves ONNX files converted from the original checkpoints; their license files sit next to the chunks.
	import { modelUrl } from '#lib/data.ts';
	import type { App } from '#lib/state/app.svelte.ts';

	let { app, open = $bindable(false) }: { app: App; open?: boolean } = $props();

	let dialog: HTMLDialogElement;
	$effect(() => {
		if (open && !dialog.open) dialog.showModal();
		else if (!open && dialog.open) dialog.close();
	});
</script>

<dialog bind:this={dialog} onclose={() => (open = false)} aria-labelledby="licenses-title" data-testid="licenses-dialog">
	<header>
		<h2 id="licenses-title">Models &amp; licenses</h2>
		<button class="close" aria-label="Close" onclick={() => dialog.close()}>✕</button>
	</header>
	<p class="muted">
		Each model runs in your browser from an ONNX file converted from its original checkpoint, with a trimmed copy
		of its inference code. The original authors hold the copyright; the license texts come with each model.
	</p>
	{#each app.models as model (model.name)}
		<section>
			<h3>{model.title} <span class="muted">· {model.task ?? 'classification'}</span></h3>
			{#if model.credits}
				{@const c = model.credits}
				<p class="muted">{c.copyright}</p>
				<dl>
					<dt>Code</dt>
					<dd><a href={c.code.url} target="_blank" rel="noopener">{c.code.label}</a> · {c.code.license}</dd>
					<dt>Weights</dt>
					<dd><a href={c.weights.url} target="_blank" rel="noopener">{c.weights.label}</a> · {c.weights.license}</dd>
					<dt>Files</dt>
					<dd>
						{#each c.files as file, i (file)}{#if i > 0}{', '}{/if}<a href="{modelUrl(model.name)}/{file}" target="_blank"
								rel="noopener">{file}</a>{/each}
					</dd>
				</dl>
			{:else}
				<p class="muted">No credits in this build's index.json.</p>
			{/if}
		</section>
	{/each}
	<p class="muted">
		The probes and layer weights of TabPFN v1 come from
		<a href="https://github.com/amirbalef/is_one_layer_enough" target="_blank" rel="noopener">is_one_layer_enough</a>
		(MIT). Built with onnxruntime-web, KaTeX and coi-serviceworker (MIT).
	</p>
</dialog>

<style>
	dialog {
		border: 1px solid var(--border);
		border-radius: 10px;
		background: var(--surface-raised);
		color: var(--text);
		padding: 16px 20px 20px;
		width: min(620px, calc(100vw - 32px));
		max-height: calc(100vh - 32px);
	}
	dialog::backdrop {
		background: rgb(0 0 0 / 0.4);
	}
	header {
		display: flex;
		align-items: flex-start;
	}
	h2 {
		flex: 1;
		margin: 0;
		font-size: 16px;
	}
	h3 {
		margin: 0 0 2px;
		font-size: 14px;
	}
	section {
		margin-top: 14px;
	}
	p {
		margin: 4px 0;
	}
	dl {
		display: grid;
		grid-template-columns: auto 1fr;
		gap: 2px 12px;
		margin: 4px 0 0;
	}
	dt {
		color: var(--muted);
	}
	dd {
		margin: 0;
	}
	.close {
		border: none;
		background: none;
		color: var(--muted);
		font-size: 16px;
		cursor: pointer;
	}
	.muted {
		color: var(--muted);
	}
</style>
