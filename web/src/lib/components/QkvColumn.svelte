<script lang="ts">
	// The query, key and value of one attention as one flow column: per row three stacked
	// sub-strips (Q, K, V) of the selected head. Each sub-strip has its own color domain; the title
	// click opens the three matrices side by side.
	import { nr } from '#lib/numbering.ts';
	import type { FlowColumn } from '#lib/flow.ts';
	import { rowName, stripProps, stripWidth } from '#lib/renderers/props.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { fill, headMatrix, type MatrixView } from '#lib/tensor.ts';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import RowStrips from '#lib/viz/RowStrips.svelte';
	import type { Section } from '#lib/types.ts';
	import { renderContext } from './context.ts';

	let { app, section, column }: { app: App; section: Section; column: Extract<FlowColumn, { kind: 'qkv' }> } =
		$props();

	const stages = $derived([column.query, column.key, column.value]);
	const ctx = $derived(renderContext(app, false, 1, section));
	// from app's head, not ctx: ctx is rebuilt on every hover, the matrices must not be
	const views = $derived(
		stages.map((s) => headMatrix(app.result!.outputs[fill(s.output, app.layerOf(section))], app.headOf(section)))
	);
	const domains = $derived(views.map((v) => robustMax(v)));
	/** Q, K, V interleaved row by row, each scaled by its own domain (display only) */
	const view = $derived<MatrixView>({
		rows: views[0].rows * 3,
		cols: views[0].cols,
		get: (r, c) => views[r % 3].get(Math.floor(r / 3), c) / domains[r % 3]
	});
	const describe = (r: number, c: number, _v: number, sub: number) => [
		rowName(r, ctx),
		`${stages[sub].title}, head ${nr(ctx.head)}, dim ${nr(c)}: ${formatValue(views[sub].get(r, c))}`
	];
	const title = $derived(stages.map((s) => s.title).join(' / '));
	const hint = $derived(
		[...stages.map((s) => `${s.title}: ${s.formula}`), `Per row from top: ${title} (click to enlarge)`].join('\n')
	);
	const label = $derived(`${title}, head ${nr(ctx.head)}: ${views[0].rows} rows × ${views[0].cols} dimensions each`);
</script>

<div class="column stage" data-col={column.id} data-stage={column.id}>
	<button
		class="title"
		title={hint}
		onclick={() => (app.expanded = { section: section.id, stage: column.id })}
	>
		<span class="text">Q · K · V</span>
	</button>
	<RowStrips {view} kind="diverging" domain={1} width={stripWidth(view.cols, ctx)} rowSpan={3} {describe} {label}
		{...stripProps(ctx, column.query)}
		onpick={(row) => app.inspect(row, { kind: 'stage', section: section.id, stage: column.id, layer: app.layerOf(section) })} />
</div>

<style>
	.column {
		display: flex;
		flex-direction: column;
		align-items: flex-end;
		min-width: 44px;
	}
	.title {
		all: unset;
		box-sizing: border-box;
		contain: inline-size;
		align-self: stretch;
		min-width: 24px;
		height: var(--head-h);
		display: flex;
		align-items: flex-end;
		padding-bottom: 3px;
		font-size: 9.5px;
		line-height: 1.15;
		color: var(--muted);
		cursor: pointer;
	}
	.title:hover,
	.title:focus-visible {
		color: var(--accent);
	}
	.title:focus-visible {
		outline: 2px solid var(--accent);
	}
</style>
