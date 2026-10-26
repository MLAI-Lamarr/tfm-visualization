<script lang="ts">
	import type { App } from '#lib/state/app.svelte.ts';

	let { app }: { app: App } = $props();
</script>

<div class="bar">
	<span class="status" data-testid="status" data-status={app.status} data-result-version={app.resultVersion}>
		{#if app.status === 'loading'}
			Loading model… {app.progress.total ? `${app.progress.loaded}/${app.progress.total} chunks` : ''}
		{:else if app.status === 'running'}
			Running…
		{:else if app.status === 'error'}
			Error: {app.error}
		{:else if app.inputProblem}
			{app.inputProblem}
		{:else if app.stale}
			Input changed
		{:else if app.result}
			Up to date · {app.result.ms.toFixed(0)} ms
		{/if}
	</span>
	<label class="live">
		<input type="checkbox" checked={app.live} onchange={(e) => app.setLive(e.currentTarget.checked)} />
		Live
	</label>
	{#if !app.live}
		<button onclick={() => app.run()} disabled={app.status !== 'ready' || !app.stale || !!app.inputProblem}>
			Run
		</button>
	{/if}
</div>

<style>
	.bar {
		display: flex;
		align-items: center;
		gap: 16px;
		min-height: 36px;
	}
	.status {
		flex: 1;
		color: var(--muted);
	}
	.status[data-status='error'] {
		color: var(--danger);
	}
	.live {
		display: flex;
		align-items: center;
		gap: 6px;
	}
</style>
