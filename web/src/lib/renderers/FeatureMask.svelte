<script lang="ts">
	// (batch, features) bool: which features the model keeps. Not per row, so in the flow it is a
	// top-aligned column of marks.
	import { batchRow } from '#lib/tensor.ts';
	import type { RendererProps } from './props.ts';

	let { tensor, ctx }: RendererProps = $props();

	const view = $derived(batchRow(tensor));
</script>

{#if ctx.large}
<ul class="large">
	{#each { length: view.cols } as _, c}
		{@const kept = view.get(0, c) !== 0}
		<li class:dropped={!kept}>
			<span class="icon" aria-hidden="true">{kept ? '✓' : '✕'}</span>
			<span class="name">{ctx.featureNames[c] ?? `feature ${c}`}</span>
			<span class="state">{kept ? 'kept' : 'dropped: constant on train rows'}</span>
		</li>
	{/each}
</ul>
{:else}
	<!-- not per row: one mark per feature, top-aligned -->
	<div class="marks">
		{#each { length: view.cols } as _, c}
			{@const kept = view.get(0, c) !== 0}
			<span class:dropped={!kept} title="{ctx.featureNames[c] ?? `feature ${c}`}: {kept ? 'kept' : 'dropped (constant on train rows)'}">{kept ? '✓' : '✕'}</span>
		{/each}
	</div>
{/if}

<style>
	.marks {
		display: flex;
		flex-direction: column;
		width: 24px;
		font-size: 11px;
		line-height: var(--row-h);
		color: var(--good);
		text-align: center;
	}
	.marks .dropped {
		color: var(--danger);
	}
	ul {
		list-style: none;
		margin: 0;
		padding: 0;
		font-size: 12px;
		display: grid;
		gap: 2px;
	}
	li {
		display: flex;
		gap: 6px;
		align-items: baseline;
	}
	.icon {
		width: 12px;
		color: var(--good);
	}
	.dropped .icon {
		color: var(--danger);
	}
	.name {
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
	}
	.state {
		color: var(--muted);
		display: none;
	}
	.large .state,
	.dropped .state {
		display: inline;
	}
</style>
