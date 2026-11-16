<script lang="ts">
	// The logit lens per row: for every listed row, each layer's probe probabilities (L1 … L12)
	// and the final decoder's (Out) as small stacked columns, the shown layer outlined. Below the
	// rows, each probe's test accuracy. Click a cell to pin its row, show its layer and open the row
	// dialog of that probe (or, for Out, of the section's prediction stage). Train rows
	// are gray: their label is part of the input, so their outputs are no predictions.
	import { nr } from '#lib/numbering.ts';
	import { blocks, LAYOUT } from '#lib/layout.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { at, fill } from '#lib/tensor.ts';
	import { classColor } from '#lib/viz/colors.ts';
	import { theme } from '#lib/viz/theme.svelte.ts';
	import { TRAIN_ROW_NOTE } from '#lib/renderers/props.ts';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';
	import type { Section } from '#lib/types.ts';
	import { lensWords, logitLens } from '#lib/structure.ts';

	let { app, section }: { app: App; section: Section } = $props();

	const CELL = 5;
	const GAP = 1;
	const FINAL_GAP = 4;
	const FOOTER = 28;

	const structure = $derived(app.manifest!.structure);
	const outputs = $derived(app.result!.outputs);
	const classes = $derived(app.dataset!.class_names);
	const lens = $derived(logitLens(structure));
	const words = $derived(lensWords(structure));
	const count = $derived(lens?.count ?? 0);
	const columns = $derived([
		...Array.from({ length: count }, (_, l) => ({
			layer: l as number | null,
			name: `Layer ${nr(l)} ${words.noun}`,
			probs: outputs[fill(lens!.lens.probs, l)],
			accuracy: at(outputs[fill(lens!.lens.accuracy, l)], 0)
		})),
		{ layer: null, name: 'Final decoder', probs: outputs[structure.final.probs], accuracy: at(outputs[structure.final.accuracy], 0) }
	]);
	const xOf = (i: number) => i * (CELL + GAP) + (i === columns.length - 1 ? FINAL_GAP : 0);
	const width = $derived(xOf(columns.length - 1) + CELL);
	const rows = $derived(app.result!.rows);
	const rowList = (from: number, to: number) => Array.from({ length: Math.min(to, rows) - from }, (_, i) => from + i);
	const pct = (v: number) => (Number.isNaN(v) ? '–' : `${(100 * v).toFixed(0)}%`);

	function segments(column: (typeof columns)[number], row: number) {
		let y = LAYOUT.row - 1;
		const h = LAYOUT.row - 2;
		return classes.map((_, k) => {
			const size = at(column.probs, row, 0, k) * h;
			y -= size;
			return { k, y, size };
		});
	}

	function columnAt(event: PointerEvent | MouseEvent) {
		const rect = (event.currentTarget as Element).getBoundingClientRect();
		const x = event.clientX - rect.left;
		const i = Math.floor(x / (CELL + GAP));
		return Math.max(0, Math.min(columns.length - 1, x >= xOf(columns.length - 1) ? columns.length - 1 : i));
	}

	function hover(event: PointerEvent, row: number) {
		const column = columns[columnAt(event)];
		const train = row < app.result!.trainSize;
		tooltip.show(event, [
			`${column.name}, ${train ? 'train' : 'test'} row ${nr(row)}`,
			...(train ? [TRAIN_ROW_NOTE] : classes.map((name, k) => `${name}: ${(100 * at(column.probs, row, 0, k)).toFixed(1)}%`))
		]);
		app.hover = row;
	}

	function click(event: MouseEvent, row: number) {
		const column = columns[columnAt(event)];
		app.inspect(
			row,
			column.layer !== null
				? { kind: 'probe', layer: column.layer }
				: { kind: 'stage', section: section.id, stage: section.stages.at(-1)!.id, layer: null }
		);
	}
</script>

<div class="column" data-col="logit-lens">
	<div class="title" title="Each layer's {words.noun} prediction per row (L1 … L{count}), then the final output">
		<span>L1 … L{count} · Out</span>
	</div>
	{#each blocks(app.rowLines) as b}
		{#if b.kind === 'space'}
			<div style:height="{b.height}px"></div>
		{:else}
			{#each rowList(b.from, b.to) as r}
				<svg
					{width}
					height={LAYOUT.row}
					class:pinned={r === app.focus}
					class:hovered={r === app.hover && r !== app.focus}
					role="presentation"
					onpointermove={(e) => hover(e, r)}
					onpointerleave={() => {
						tooltip.hide();
						app.hover = null;
					}}
					onclick={(e) => click(e, r)}
				>
					{#each columns as column, i}
						{#if r < app.result!.trainSize}
							<rect class="train" x={xOf(i)} y="1" width={CELL} height={LAYOUT.row - 2} />
						{:else}
							{#each segments(column, r) as s}
								<rect x={xOf(i)} y={s.y} width={CELL} height={Math.max(s.size - 0.5, 0)} fill={classColor(s.k, theme.dark)} />
							{/each}
						{/if}
						{#if column.layer === app.layerOf(lens!.section)}
							<rect class="current" x={xOf(i) - 0.5} y="0.5" width={CELL + 1} height={LAYOUT.row - 1} />
						{/if}
					{/each}
				</svg>
			{/each}
		{/if}
	{/each}
	<svg class="footer" {width} height={FOOTER + 12} aria-label="Test accuracy per layer">
		{#each columns as column, i}
			{@const h = Number.isNaN(column.accuracy) ? 0 : column.accuracy * FOOTER}
			<rect
				class="accuracy"
				x={xOf(i)}
				y={FOOTER - h}
				width={CELL}
				height={Math.max(h, 0.5)}
				role="presentation"
				onpointermove={(e) => tooltip.show(e, [`${column.name}`, `test accuracy: ${pct(column.accuracy)}`])}
				onpointerleave={() => tooltip.hide()}
			/>
		{/each}
		<line x1="0" x2={width} y1={FOOTER} y2={FOOTER} class="baseline" />
		<text x="0" y={FOOTER + 10}>accuracy</text>
	</svg>
</div>

<style>
	.column {
		display: flex;
		flex-direction: column;
	}
	.title {
		height: var(--head-h);
		display: flex;
		align-items: flex-end;
		padding-bottom: 3px;
		box-sizing: border-box;
		font-size: 10px;
		color: var(--muted);
		white-space: nowrap;
	}
	svg {
		display: block;
		cursor: pointer;
		overflow: visible;
	}
	svg.pinned {
		outline: 1px solid var(--text);
	}
	svg.hovered {
		outline: 1px dashed var(--muted);
	}
	.train {
		fill: var(--band-hover);
	}
	.current {
		fill: none;
		stroke: var(--text);
		stroke-width: 1px;
	}
	.footer {
		margin-top: 6px;
		cursor: default;
	}
	.accuracy {
		fill: var(--series-1);
	}
	.baseline {
		stroke: var(--axis);
		stroke-width: 1px;
	}
	text {
		font-size: 9px;
		fill: var(--muted);
	}
</style>
