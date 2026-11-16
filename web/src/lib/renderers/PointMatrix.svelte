<script lang="ts">
	// Learned points that are not rows (a cell's inducing points, after they attended to the train
	// rows): points × dimensions of the selected cell (and head), one heatmap in both modes. Its rows
	// are points, so it does not line up with the table.
	import { nr } from '#lib/numbering.ts';
	import ColorLegend from '#lib/viz/ColorLegend.svelte';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import type { RendererProps } from './props.ts';
	import { pointView } from './views.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	const head = $derived(ctx.head);
	const cell = $derived(ctx.cell);
	const view = $derived(pointView(stage.kind, tensor, { head, cell, token: 0 }));
	const domain = $derived(view ? robustMax(view) : 1);
	const perHead = $derived(stage.kind === 'point_head_vectors');
	const where = $derived(`${ctx.cellName(cell)}${perHead ? `, head ${nr(head)}` : ''}`);
	const describe = (p: number, c: number, v: number) => [`inducing point ${nr(p)}`, `${where}, dim ${nr(c)}: ${formatValue(v)}`];
	const size = $derived(ctx.large ? 2 : 1);
</script>

{#if view}
	<figure>
		<figcaption>{view.rows} inducing points × {view.cols} dimensions · {where}</figcaption>
		<Heatmap {view} kind="diverging" {domain} width={Math.min(view.cols * 2 * size, 360 * ctx.scale)}
			height={view.rows * size} label="{stage.title}: {where}" {describe} />
		{#if ctx.large}<ColorLegend kind="diverging" {domain} />{/if}
	</figure>
{/if}

<style>
	figure {
		margin: 0;
	}
	figcaption {
		font-size: 10px;
		color: var(--muted);
		margin-bottom: 2px;
		max-width: 180px;
	}
</style>
