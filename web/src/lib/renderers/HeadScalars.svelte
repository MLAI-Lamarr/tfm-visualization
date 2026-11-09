<script lang="ts">
	// (batch, heads): one number per head (e.g. a query's length scale a_h · log n), the selected head
	// marked. The same for every row.
	import { nr } from '#lib/numbering.ts';
	import { at } from '#lib/tensor.ts';
	import { formatValue } from '#lib/viz/domain.ts';
	import type { RendererProps } from './props.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	const values = $derived(Array.from({ length: tensor.dims[1] }, (_, h) => at(tensor, 0, h)));
</script>

<table aria-label="{stage.title} per head">
	<tbody>
		{#each values as v, h}
			<tr class:selected={h === ctx.head}><th>head {nr(h)}</th><td>{formatValue(v)}</td></tr>
		{/each}
	</tbody>
</table>

<style>
	table {
		border-collapse: collapse;
		font-size: 10px;
		font-variant-numeric: tabular-nums;
	}
	th {
		font-weight: normal;
		color: var(--muted);
		text-align: left;
		padding-right: 6px;
	}
	td {
		text-align: right;
	}
	tr.selected {
		font-weight: 600;
		color: var(--accent);
	}
</style>
