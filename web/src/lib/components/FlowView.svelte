<script lang="ts">
	// The forward pass, section by section as the view spec lists them. Per-layer sections show
	// the layer picked in the navigator.
	import type { App } from '#lib/state/app.svelte.ts';
	import LayerNavigator from './LayerNavigator.svelte';
	import SectionView from './SectionView.svelte';
	import StageDialog from './StageDialog.svelte';

	let { app }: { app: App } = $props();
</script>

<div class="sticky"><LayerNavigator {app} /></div>
{#each app.manifest!.view.sections as section (section.id)}
	<SectionView {app} {section} />
{/each}
<StageDialog {app} />

<style>
	.sticky {
		position: sticky;
		top: 0;
		z-index: 10;
		background: var(--bg);
		padding-bottom: 4px;
	}
</style>
