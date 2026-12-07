<script lang="ts">
	// The logit lens per row: for every listed row, each layer's probe probabilities (L1 … L12)
	// and the final decoder's (Out) as small stacked columns, the shown layer outlined (regression: each
	// decoder's ŷ as a cell on the target scale). Below the rows, each probe's test accuracy (regression:
	// test R², RMSE in the tooltip). Click a cell to pin its row, show its layer and open the row
	// dialog of that probe (or, for Out, of the section's prediction stage). Train rows
	// are gray: their label is part of the input, so their outputs are no predictions.
	import { LENS_CELL, LENS_GAP, lensWidth, lensX } from '#lib/lens.ts';
	import { nr } from '#lib/numbering.ts';
	import { blocks, LAYOUT } from '#lib/layout.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { at } from '#lib/tensor.ts';
	import { classColor } from '#lib/viz/colors.ts';
	import { theme } from '#lib/viz/theme.svelte.ts';
	import { TRAIN_ROW_NOTE } from '#lib/renderers/props.ts';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';
	import type { Section } from '#lib/types.ts';
	import { decoders, lensWords, logitLens, type Decoder } from '#lib/structure.ts';
	import { formatR2, formatTarget } from '#lib/viz/target.ts';

	let { app, section }: { app: App; section: Section } = $props();

	const CELL = LENS_CELL;
	const GAP = LENS_GAP;
	const FOOTER = 28;

	const structure = $derived(app.manifest!.structure);
	const outputs = $derived(app.result!.outputs);
	const classes = $derived(app.dataset!.class_names);
	const lens = $derived(logitLens(structure));
	const words = $derived(lensWords(structure));
	const count = $derived(lens?.count ?? 0);
	const columns = $derived(
		decoders(structure, outputs).map((d) => ({
			...d,
			name: d.layer === null ? 'Final decoder' : `Layer ${nr(d.layer)} ${words.noun}`
		}))
	);
	type Column = Decoder & { name: string };
	/** the footer's bar per decoder: accuracy, or R² (clamped to [0, 1]) */
	const score = (c: Column) => (c.task === 'classification' ? c.accuracy : c.r2);
	const scoreLabel = $derived(columns[0]?.task === 'regression' ? 'R²' : 'accuracy');
	const scoreText = (c: Column) =>
		c.task === 'classification' ? `test accuracy: ${pct(c.accuracy)}` : `test R² ${formatR2(c.r2)} · RMSE ${formatTarget(c.rmse)}`;
	const xOf = (i: number) => lensX(i, columns.length);
	const width = $derived(lensWidth(columns.length));
	const rows = $derived(app.result!.rows);
	const rowList = (from: number, to: number) => Array.from({ length: Math.min(to, rows) - from }, (_, i) => from + i);
	const pct = (v: number) => (Number.isNaN(v) ? '–' : `${(100 * v).toFixed(0)}%`);

	function segments(column: Column, row: number) {
		if (column.task !== 'classification') return [];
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
			...(train
				? [TRAIN_ROW_NOTE]
				: column.task === 'classification'
					? classes.map((name, k) => `${name}: ${(100 * at(column.probs, row, 0, k)).toFixed(1)}%`)
					: [
							`ŷ = ${formatTarget(at(column.pred, row, 0))}`,
							`10–90%: [${formatTarget(at(column.lower, row, 0))}, ${formatTarget(at(column.upper, row, 0))}]`,
							`true y = ${formatTarget(app.labels[row])}`
						])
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
	<div class="title" title="Each layer's {words.noun} prediction per row (L1 … L{count}), then the final output{columns[0]?.task === 'regression' ? ' (color: ŷ on the target scale)' : ''}">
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
						{:else if column.task === 'regression'}
							{@const v = at(column.pred, r, 0)}
							<rect x={xOf(i)} y="1" width={CELL} height={LAYOUT.row - 2} fill={app.targetScale.color(v, theme.dark)} />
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
	<svg class="footer" {width} height={FOOTER + 12} aria-label="Test {scoreLabel} per layer">
		{#each columns as column, i}
			{@const v = score(column)}
			{@const h = Number.isNaN(v) ? 0 : Math.max(0, Math.min(1, v)) * FOOTER}
			<rect
				class="accuracy"
				x={xOf(i)}
				y={FOOTER - h}
				width={CELL}
				height={Math.max(h, 0.5)}
				role="presentation"
				onpointermove={(e) => tooltip.show(e, [`${column.name}`, scoreText(column)])}
				onpointerleave={() => tooltip.hide()}
			/>
		{/each}
		<line x1="0" x2={width} y1={FOOTER} y2={FOOTER} class="baseline" />
		<text x="0" y={FOOTER + 10}>{scoreLabel}</text>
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
