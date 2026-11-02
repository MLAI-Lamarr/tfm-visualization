<script lang="ts">
	// A color scale explained: the gradient with its end and middle values and what each end means.
	// Values beyond the domain saturate to the end colors.
	import { gradient, type ScaleKind } from './colors.ts';
	import { formatValue } from './domain.ts';
	import { theme } from './theme.svelte.ts';

	let { kind, domain, width = 132 }: { kind: ScaleKind; domain: number; width?: number } = $props();

	const ticks = $derived(
		kind === 'sequential'
			? [
					{ value: 0, meaning: 'low' },
					{ value: domain / 2, meaning: '' },
					{ value: domain, meaning: 'high' }
				]
			: [
					{ value: -domain, meaning: 'negative' },
					{ value: 0, meaning: '≈ 0' },
					{ value: domain, meaning: 'positive' }
				]
	);
</script>

<div class="legend" style:width="{width}px" title="Values beyond ±{formatValue(domain)} get the end colors">
	<span class="bar" style:background={gradient(kind, theme.dark)}></span>
	<div class="ticks">
		{#each ticks as t}
			<span><b>{formatValue(t.value)}</b>{#if t.meaning}<br />{t.meaning}{/if}</span>
		{/each}
	</div>
</div>

<style>
	.legend {
		font-size: 10px;
		color: var(--muted);
		font-variant-numeric: tabular-nums;
	}
	.bar {
		display: block;
		height: 8px;
		border-radius: 4px;
	}
	.ticks {
		display: flex;
		justify-content: space-between;
		margin-top: 2px;
		line-height: 1.2;
	}
	.ticks span:nth-child(2) {
		text-align: center;
	}
	.ticks span:last-child {
		text-align: right;
	}
	b {
		font-weight: 600;
		color: var(--text);
	}
</style>
