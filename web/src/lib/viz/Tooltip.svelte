<script lang="ts">
	import { tooltip } from './tooltip.svelte.ts';
</script>

{#if tooltip.visible}
	<div class="tooltip" style:left="{tooltip.x + 14}px" style:top="{tooltip.y + 14}px" role="tooltip">
		{#each tooltip.lines as line, i}<div class:head={i === 0}>{line}</div>{/each}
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
		max-width: 320px;
	}
	.head {
		font-weight: 600;
	}
</style>
