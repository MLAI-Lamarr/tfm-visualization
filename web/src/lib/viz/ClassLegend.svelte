<script lang="ts">
	import { classColor } from './colors.ts';
	import { theme } from './theme.svelte.ts';

	let { names }: { names: string[] } = $props();
</script>

<ul class="legend" aria-label="Classes">
	{#each names as name, k}
		<li><span class="swatch" style:background={classColor(k, theme.dark)}></span>{name}</li>
	{/each}
</ul>

<style>
	.legend {
		list-style: none;
		margin: 4px 0 0;
		padding: 0;
		display: flex;
		flex-wrap: wrap;
		gap: 2px 10px;
		font-size: 11px;
		color: var(--muted);
	}
	li {
		display: flex;
		align-items: center;
		gap: 4px;
	}
	.swatch {
		width: 8px;
		height: 8px;
		border-radius: 2px;
	}
</style>
