<script lang="ts">
	// Consecutive per-head stages, shown for one head at a time like a stack of cards, with a
	// pager and a thumbnail of every head's attention map.
	import type { App } from '#lib/state/app.svelte.ts';
	import { fill, headMatrix } from '#lib/tensor.ts';
	import type { Section, Stage } from '#lib/types.ts';
	import { robustMax } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import StageCard from './StageCard.svelte';

	let { app, section, stages }: { app: App; section: Section; stages: Stage[] } = $props();

	const heads = $derived(app.manifest!.view.layers.heads);
	const thumbStage = $derived([...stages].reverse().find((s) => s.renderer === 'AttentionMatrix'));
	const thumbTensor = $derived(thumbStage && app.result!.outputs[fill(thumbStage.output, app.layer)]);
</script>

<div class="stack" style:--depth={Math.min(heads - 1, 3)}>
	<div class="head-bar">
		<div class="pager">
			<button aria-label="Previous head" disabled={app.head === 0} onclick={() => (app.head -= 1)}>‹</button>
			<span data-testid="head">Head {app.head} / {heads - 1}</span>
			<button aria-label="Next head" disabled={app.head === heads - 1} onclick={() => (app.head += 1)}>›</button>
		</div>
		{#if thumbTensor}
			<div class="thumbs" aria-label="{thumbStage!.title} of every head">
				{#each { length: heads } as _, h}
					{@const view = headMatrix(thumbTensor, h)}
					<button class="thumb" class:selected={h === app.head} onclick={() => (app.head = h)}
						aria-label="Head {h}">
						<Heatmap {view} kind="sequential" domain={robustMax(view, app.result!.trainSize)}
							width={36} height={36} label="{thumbStage!.title}, head {h}"
							describe={() => [`Head ${h}`, 'click to show this head']} />
						<span>{h}</span>
					</button>
				{/each}
			</div>
		{/if}
	</div>
	<div class="cards">
		{#each stages as stage, i}
			{#if i > 0}<span class="arrow" aria-hidden="true">→</span>{/if}
			<StageCard {app} {section} {stage} />
		{/each}
	</div>
</div>

<style>
	.stack {
		position: relative;
		border: 1px solid var(--border);
		border-radius: 10px;
		padding: 10px;
		background: var(--bg);
		/* the other heads, peeking out behind */
		box-shadow:
			4px 4px 0 -1px var(--bg), 4px 4px 0 0 var(--border),
			8px 8px 0 -1px var(--bg), 8px 8px 0 0 var(--border);
		margin: 0 8px 8px 0;
	}
	.head-bar {
		display: flex;
		align-items: center;
		gap: 16px;
		flex-wrap: wrap;
		margin-bottom: 8px;
	}
	.pager {
		display: flex;
		align-items: center;
		gap: 6px;
		font-weight: 600;
		font-variant-numeric: tabular-nums;
	}
	.thumbs {
		display: flex;
		gap: 6px;
	}
	.thumb {
		all: unset;
		cursor: pointer;
		display: grid;
		justify-items: center;
		font-size: 10px;
		color: var(--muted);
		padding: 2px;
		border-radius: 4px;
		border: 1.5px solid transparent;
	}
	.thumb.selected {
		border-color: var(--accent);
		color: var(--text);
	}
	.thumb:focus-visible {
		outline: 2px solid var(--accent);
	}
	.cards {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 8px;
	}
	.arrow {
		color: var(--muted);
	}
</style>
