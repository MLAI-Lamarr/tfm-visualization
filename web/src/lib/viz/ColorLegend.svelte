<script lang="ts">
	import { gradient, type ScaleKind } from './colors.ts';
	import { theme } from './theme.svelte.ts';

	let { kind, domain }: { kind: ScaleKind; domain: number } = $props();
	const fmt = (v: number) => (Math.abs(v) >= 100 ? v.toFixed(0) : v.toPrecision(2));
</script>

<div class="legend">
	<span>{kind === 'sequential' ? '0' : fmt(-domain)}</span>
	<span class="bar" style:background={gradient(kind, theme.dark)}></span>
	<span>{fmt(domain)}</span>
</div>

<style>
	.legend {
		display: flex;
		align-items: center;
		gap: 4px;
		font-size: 10px;
		color: var(--muted);
		font-variant-numeric: tabular-nums;
	}
	.bar {
		flex: 0 0 48px;
		height: 6px;
		border-radius: 3px;
	}
</style>
