<script lang="ts">
	// A formula written in LaTeX (the structure spec's `formula`), typeset by KaTeX. Display only. A
	// formula KaTeX cannot parse shows its source in red instead of breaking the page; formulas.test.ts
	// renders every published one strictly.
	import katex from 'katex';

	let { tex, display = false }: { tex: string; display?: boolean } = $props();

	const html = $derived(katex.renderToString(tex, { throwOnError: false, displayMode: display }));
</script>

<span class="tex" class:display>{@html html}</span>

<style>
	.tex {
		font-size: 1.05em;
	}
	.display {
		display: block;
	}
</style>
