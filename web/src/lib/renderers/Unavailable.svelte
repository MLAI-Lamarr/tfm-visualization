<script lang="ts">
	// What a renderer shows when the selection has no data in this tensor: the last row block of a
	// token model updates only the readout tokens, so a cell's token is not there.
	import type { RenderContext } from './props.ts';
	import type { Stage } from '#lib/types.ts';

	let { stage, ctx }: { stage: Stage; ctx: RenderContext } = $props();
</script>

<div class="unavailable" class:large={ctx.large} title="{stage.title} has no {ctx.tokenName(ctx.token)}: this step updates only the readout tokens">
	{ctx.large ? `${stage.title} updates only the readout tokens: pick a readout token to see it.` : 'readouts only'}
</div>

<style>
	.unavailable {
		width: 52px;
		padding-top: 8px;
		font-size: 9.5px;
		color: var(--muted);
		text-align: right;
	}
	.unavailable.large {
		width: auto;
		font-size: 13px;
		text-align: left;
	}
</style>
