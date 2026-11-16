<script lang="ts">
	import Tex from './Tex.svelte';
	import { tooltip } from './tooltip.svelte.ts';

	let width = $state(0);
	let innerWidth = $state(0);
	/** right of the pointer, or left of it when a wide tooltip (a long formula) would leave the window */
	const left = $derived(tooltip.x + 14 + width > innerWidth - 8 ? Math.max(8, tooltip.x - 14 - width) : tooltip.x + 14);
</script>

<svelte:window bind:innerWidth />

{#if tooltip.visible}
	<div class="tooltip" bind:clientWidth={width} style:left="{left}px" style:top="{tooltip.y + 14}px" role="tooltip">
		{#each tooltip.lines as line, i}<div class:head={i === 0}>{line}</div>{/each}
		{#if tooltip.tex}<div class="formula"><Tex tex={tooltip.tex} /></div>{/if}
	</div>
{/if}

<style>
	.tooltip {
		position: fixed;
		z-index: 100;
		pointer-events: none;
		background: var(--surface-raised);
		color: var(--text);
		border: 1px solid var(--border);
		border-radius: 6px;
		padding: 6px 8px;
		font-size: 12px;
		font-variant-numeric: tabular-nums;
		box-shadow: 0 4px 12px rgb(0 0 0 / 0.12);
	}
	.tooltip > div:not(.formula) {
		max-width: 320px;
	}
	.head {
		font-weight: 600;
	}
	.formula {
		margin-top: 4px;
		font-size: 13px;
		white-space: nowrap;
	}
</style>
