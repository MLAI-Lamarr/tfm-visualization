<script lang="ts">
	// One header group of the flow (a section of the structure): its title (with the layer pager for
	// per-layer sections), its parts (consecutive columns with the same `part`; a part with
	// per-head columns gets the head pager), the residual arcs and the columns (lib/flow.ts: one per
	// stage, Q / K / V of an attention share one). Collapsed, it
	// shows only its last stage (its output) and no logit lens; sections where that changes nothing
	// get no toggle. With a logit lens (SECTION_VIEW), a last part shows every layer's probe prediction per row.
	import { nr } from '#lib/numbering.ts';
	import { flowColumns, leadStage, type FlowColumn } from '#lib/flow.ts';
	import { LAYOUT } from '#lib/layout.ts';
	import { PER_CELL, PER_HEAD, PER_TOKEN } from '#lib/renderers/index.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import type { Section, Stage } from '#lib/types.ts';
	import { cellLabel, headCount, layerCount, residualInput, shapeKind, tokenLabel } from '#lib/structure.ts';
	import { SECTION_VIEW } from '#lib/view.ts';
	import LogitLensColumn from './LogitLensColumn.svelte';
	import QkvColumn from './QkvColumn.svelte';
	import StageColumn from './StageColumn.svelte';

	let { app, section }: { app: App; section: Section } = $props();

	const structure = $derived(app.manifest!.structure);
	const cells = $derived(app.cells);
	const names = $derived(app.dataset!.feature_names);
	const tokens = $derived(cells ? cells.readout + cells.count : 0);
	const logitLens = $derived(SECTION_VIEW[section.role].logitLens);
	const collapsible = $derived(section.stages.length > 1 || logitLens);
	const collapsed = $derived(collapsible && !!app.collapsed[section.id]);
	const parts = $derived.by(() => {
		const out: { title: string; columns: FlowColumn[] }[] = [];
		for (const column of flowColumns(collapsed ? section.stages.slice(-1) : section.stages)) {
			const title = leadStage(column).part ?? '';
			const last = out.at(-1);
			if (last && (collapsed || last.title === title)) last.columns.push(column);
			else out.push({ title, columns: [column] });
		}
		const kind = (c: FlowColumn) => (c.kind === 'qkv' ? c.query.kind : shapeKind(structure, section, c.stage));
		return out.map((p) => ({
			...p,
			perHead: p.columns.some((c) => PER_HEAD.has(kind(c))),
			perCell: p.columns.some((c) => PER_CELL.has(kind(c))),
			perToken: p.columns.some((c) => PER_TOKEN.has(kind(c)))
		}));
	});

	// Column positions, measured after layout, for the residual arcs
	let element: HTMLElement;
	let columns = $state<Record<string, { x: number; width: number }>>({});

	function measure() {
		const left = element.getBoundingClientRect().left;
		const out: typeof columns = {};
		for (const col of element.querySelectorAll<HTMLElement>('[data-col]')) {
			const rect = col.getBoundingClientRect();
			out[col.dataset.col!] = { x: rect.left - left, width: rect.width };
		}
		columns = out;
	}

	$effect(() => {
		void collapsed; // columns change
		const observer = new ResizeObserver(measure);
		observer.observe(element);
		for (const col of element.querySelectorAll('[data-col]')) observer.observe(col);
		return () => observer.disconnect();
	});

	const arcs = $derived(
		(collapsed ? [] : section.stages).flatMap((stage) => {
			const target = columns[stage.id];
			const from = residualInput(stage);
			if (!target || !from) return [];
			const source = from === 'input' ? { x: 0, width: 0 } : columns[from];
			if (!source) return [];
			// leave right of the source's center and land left of the target's, so an arc landing on a
			// column never meets the one leaving it
			return [{ stage, x1: source.x + source.width * 0.65, x2: target.x + target.width * 0.35 }];
		})
	);
	const ARC = LAYOUT.arc;
	/** height of the arc's straight run (and its label) */
	const PEAK = 5;
	/** every arc has the same shape: a rounded rise, a straight run at PEAK, and a rounded fall that lands
	 * at 45° (narrow arcs only shrink the rise and fall); orient="auto" turns the arrowhead along it */
	function arcPath(x1: number, x2: number) {
		const k = Math.min(2 * (ARC - PEAK), (x2 - x1) / 2);
		return `M ${x1} ${ARC} Q ${x1 + k / 2} ${PEAK}, ${x1 + k} ${PEAK} L ${x2 - k} ${PEAK} Q ${x2 - k / 2} ${PEAK}, ${x2} ${ARC}`;
	}

	function open(stage: Stage) {
		app.expanded = { section: section.id, stage: stage.id };
	}
</script>

<section class="section" data-section={section.id} bind:this={element}>
	<div class="section-title">
		{#if collapsible}
			<button
				class="toggle"
				aria-expanded={!collapsed}
				aria-label="{collapsed ? 'Expand' : 'Collapse'} {section.title}"
				title={collapsed ? 'Show every step' : 'Show only the output'}
				onclick={() => (app.collapsed[section.id] = !collapsed)}
			>{collapsed ? '▸' : '▾'}</button>
		{/if}
		<h2>{section.title}{section.per_layer ? ` ${nr(app.layerOf(section))}` : ''}</h2>
		{#if section.per_layer}
			<div class="pager">
				<button aria-label="Previous layer" disabled={app.layerOf(section) === 0}
					onclick={() => app.setLayer(section, app.layerOf(section) - 1)}>‹</button>
				<span data-testid="layer">Layer {nr(app.layerOf(section))} / {layerCount(section)}</span>
				<button aria-label="Next layer" disabled={app.layerOf(section) === layerCount(section) - 1}
					onclick={() => app.setLayer(section, app.layerOf(section) + 1)}>›</button>
			</div>
		{/if}
	</div>
	<div class="parts">
		{#each parts as part}
			<div class="part" data-part={part.title}>
				<div class="part-title">
					{#if part.title && !collapsed}<span class="name">{part.title}</span>{/if}
					{#if part.perCell && cells}
						<span class="pager selector" title={cellLabel(cells, app.cellIndex, names)}>
							<button aria-label="Previous cell" disabled={app.cellIndex === 0}
								onclick={() => app.selectCell(app.cellIndex - 1)}>‹</button>
							<span data-testid="cell">{cellLabel(cells, app.cellIndex, names).replace(/^Cell \d+/, `Cell ${nr(app.cellIndex)} / ${cells.count}`)}</span>
							<button aria-label="Next cell" disabled={app.cellIndex === cells.count - 1}
								onclick={() => app.selectCell(app.cellIndex + 1)}>›</button>
						</span>
					{/if}
					{#if part.perToken && cells}
						<span class="pager selector" title={tokenLabel(cells, app.token, names)}>
							<button aria-label="Previous token" disabled={app.token === 0}
								onclick={() => app.selectToken(app.token - 1)}>‹</button>
							<span data-testid="token">{tokenLabel(cells, app.token, names)}</span>
							<button aria-label="Next token" disabled={app.token === tokens - 1}
								onclick={() => app.selectToken(app.token + 1)}>›</button>
						</span>
					{/if}
					{#if part.perHead}
						<span class="pager">
							<button aria-label="Previous head" disabled={app.headOf(section) === 0}
								onclick={() => app.setHead(section, app.headOf(section) - 1)}>‹</button>
							<span data-testid="head">Head {nr(app.headOf(section))} / {headCount(section)}</span>
							<button aria-label="Next head" disabled={app.headOf(section) === headCount(section) - 1}
								onclick={() => app.setHead(section, app.headOf(section) + 1)}>›</button>
						</span>
					{/if}
				</div>
				<div class="columns" style:margin-top="{ARC}px">
					{#each part.columns as column (column.id)}
						{#if column.kind === 'qkv'}
							<QkvColumn {app} {section} {column} />
						{:else}
							<StageColumn {app} {section} stage={column.stage} />
						{/if}
					{/each}
				</div>
			</div>
		{/each}
		{#if logitLens && !collapsed}
			<div class="part" data-part="Logit lens">
				<div class="part-title"><span class="name">Logit lens</span></div>
				<div class="columns" style:margin-top="{ARC}px"><LogitLensColumn {app} {section} /></div>
			</div>
		{/if}
	</div>
	<svg class="arcs" height={ARC}>
		<defs>
			<!-- drawn pointing along +x; orient="auto" turns it to the path's end direction (down) -->
			<marker id="arrow-{section.id}" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7"
				orient="auto" markerUnits="userSpaceOnUse">
				<path d="M0 0.5 L8 4 L0 7.5 z" />
			</marker>
		</defs>
		{#each arcs as arc (arc.stage.id)}
			{@const d = arcPath(arc.x1, arc.x2)}
			<g class="residual" role="button" tabindex="0"
				aria-label="Residual into {arc.stage.title}: show the math"
				onclick={() => open(arc.stage)}
				onkeydown={(e) => (e.key === 'Enter' || e.key === ' ') && (e.preventDefault(), open(arc.stage))}>
				<title>Residual (skip connection): the block's input is added to {arc.stage.title}'s sublayer output. Click for the math.</title>
				<path class="hit" {d} />
				<path class="arc" {d} marker-end="url(#arrow-{section.id})" />
				<text x={(arc.x1 + arc.x2) / 2} y={PEAK} dominant-baseline="central" text-anchor="middle">residual</text>
			</g>
		{/each}
	</svg>
</section>

<style>
	.section {
		position: relative;
		flex: none;
	}
	.section-title {
		height: var(--section-h);
		display: flex;
		align-items: center;
		gap: 6px;
		border-bottom: 2px solid var(--border);
		white-space: nowrap;
	}
	.toggle {
		all: unset;
		cursor: pointer;
		width: 14px;
		color: var(--muted);
	}
	.toggle:hover {
		color: var(--text);
	}
	.toggle:focus-visible {
		outline: 2px solid var(--accent);
	}
	h2 {
		font-size: 14px;
		font-weight: 600;
		margin: 0;
	}
	.parts {
		display: flex;
		gap: 12px;
	}
	.part-title {
		height: var(--part-h);
		display: flex;
		align-items: center;
		gap: 8px;
		font-size: 12px;
		white-space: nowrap;
	}
	.part-title .name {
		font-weight: 600;
	}
	.pager {
		display: inline-flex;
		align-items: center;
		gap: 4px;
		font-size: 12px;
		font-variant-numeric: tabular-nums;
		color: var(--muted);
	}
	.pager button {
		padding: 0 5px;
		line-height: 16px;
	}
	/* the cell / token pager: its label (a cell's features) may be long */
	.selector > span {
		max-width: 220px;
		overflow: hidden;
		text-overflow: ellipsis;
	}
	.columns {
		display: flex;
		gap: 6px;
		align-items: flex-start;
	}
	.arcs {
		position: absolute;
		left: 0;
		top: calc(var(--section-h) + var(--part-h));
		width: 100%;
		overflow: visible;
		pointer-events: none;
	}
	.residual {
		cursor: pointer;
		pointer-events: auto;
		outline: none;
	}
	.hit {
		fill: none;
		stroke: transparent;
		stroke-width: 10px;
		pointer-events: stroke;
	}
	.arc {
		fill: none;
		stroke: var(--muted);
		stroke-width: 1.25px;
	}
	marker path {
		fill: var(--muted);
	}
	text {
		font-size: 10px;
		fill: var(--muted);
		/* a halo in the page color cuts the arc behind the label */
		paint-order: stroke;
		stroke: var(--bg);
		stroke-width: 4px;
		stroke-linejoin: round;
	}
	.residual:hover .arc,
	.residual:focus-visible .arc {
		stroke: var(--accent);
		stroke-width: 2px;
	}
	.residual:hover text,
	.residual:focus-visible text {
		fill: var(--accent);
		font-weight: 600;
	}
</style>
