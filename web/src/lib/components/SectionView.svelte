<script lang="ts">
	import { PER_HEAD } from '#lib/renderers/index.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import type { Section, Stage } from '#lib/types.ts';
	import HeadStack from './HeadStack.svelte';
	import StageCard from './StageCard.svelte';

	let { app, section }: { app: App; section: Section } = $props();

	/** Stages in order, with runs of per-head stages grouped into one head stack. */
	const groups = $derived.by(() => {
		const out: { perHead: boolean; stages: Stage[] }[] = [];
		for (const stage of section.stages) {
			const perHead = PER_HEAD.has(stage.renderer);
			const last = out.at(-1);
			if (last && perHead && last.perHead) last.stages.push(stage);
			else out.push({ perHead, stages: [stage] });
		}
		return out;
	});
</script>

<section data-section={section.id}>
	<h2>{section.title}{section.per_layer ? ` ${app.layer}` : ''}</h2>
	<div class="flow">
		{#each groups as group, i}
			{#if i > 0}<span class="arrow" aria-hidden="true">→</span>{/if}
			{#if group.perHead}
				<HeadStack {app} {section} stages={group.stages} />
			{:else}
				{#each group.stages as stage, j}
					{#if j > 0}<span class="arrow" aria-hidden="true">→</span>{/if}
					<StageCard {app} {section} {stage} />
				{/each}
			{/if}
		{/each}
	</div>
</section>

<style>
	h2 {
		font-size: 15px;
		font-weight: 600;
		margin: 20px 0 8px;
	}
	.flow {
		display: flex;
		flex-wrap: wrap;
		align-items: center;
		gap: 8px;
	}
	.arrow {
		color: var(--muted);
	}
</style>
