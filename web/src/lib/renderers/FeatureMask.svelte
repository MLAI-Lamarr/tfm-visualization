<script lang="ts">
	// (batch, features) bool: which features the model keeps.
	import { batchRow } from '#lib/tensor.ts';
	import type { RendererProps } from './props.ts';

	let { tensor, ctx }: RendererProps = $props();

	const view = $derived(batchRow(tensor));
</script>

<ul class:large={ctx.large}>
	{#each { length: view.cols } as _, c}
		{@const kept = view.get(0, c) !== 0}
		<li class:dropped={!kept}>
			<span class="icon" aria-hidden="true">{kept ? '✓' : '✕'}</span>
			<span class="name">{ctx.featureNames[c] ?? `feature ${c}`}</span>
			<span class="state">{kept ? 'kept' : 'dropped: constant on train rows'}</span>
		</li>
	{/each}
</ul>

<style>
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
