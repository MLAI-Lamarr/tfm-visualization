<script lang="ts">
	// (batch, features) bool: which features the model keeps. Not per row, so in the flow each
	// feature is one stripe over all rows: kept = tinted, dropped = hatched red.
	import { linesHeight } from '#lib/layout.ts';
	import { batchRow } from '#lib/tensor.ts';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';
	import { bandRowAt } from '#lib/bands.ts';
	import { pickRow, stripWidth, type RendererProps } from './props.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	/** the mask is not per row: a click opens the row dialog of the row whose band is under the pointer */
	function click(event: MouseEvent) {
		const row = bandRowAt(event.clientX, event.clientY);
		if (row !== null) pickRow(ctx, stage)(row);
	}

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
	<!-- one value per feature, not per row: a stripe per feature over all rows, as wide as the
	     feature columns of the neighbouring per-feature stages -->
	<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
	<div class="stripes" onclick={click} style:height="{linesHeight(ctx.lines)}px" style:width="{stripWidth(view.cols, ctx)}px">
		{#each { length: view.cols } as _, c}
			{@const kept = view.get(0, c) !== 0}
			{@const lines = [ctx.featureNames[c] ?? `feature ${c}`, kept ? 'kept' : 'dropped: constant on the train rows']}
			<span
				class="stripe"
				class:dropped={!kept}
				role="img"
				aria-label={lines.join(': ')}
				onpointermove={(e) => tooltip.show(e, lines)}
				onpointerleave={() => tooltip.hide()}
			></span>
		{/each}
	</div>
{/if}

<style>
	.stripes {
		display: flex;
		gap: 1px;
	}
	.stripe {
		flex: 1;
		cursor: pointer;
		border-radius: 2px;
		background: color-mix(in srgb, var(--good) 22%, transparent);
	}
	.stripe.dropped {
		background: repeating-linear-gradient(135deg, var(--danger) 0 2px, transparent 2px 5px);
		opacity: 0.8;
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
