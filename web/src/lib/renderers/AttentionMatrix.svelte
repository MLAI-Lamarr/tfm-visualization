<script lang="ts">
	// Placeholder until the renderer library is built: shows the tensor's shape.
	import type { RendererProps } from './props.ts';

	let { tensor }: RendererProps = $props();
</script>

<div class="placeholder">AttentionMatrix · {tensor.dims.join(' × ')}</div>

<style>
	.placeholder {
		font: 12px var(--mono);
		color: var(--muted);
		padding: 8px;
		border: 1px dashed var(--border);
		border-radius: 6px;
	}
</style>
