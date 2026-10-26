<script lang="ts">
	// One header group of the flow (a section of the structure): its title (with the layer pager for
	// per-layer sections), its parts (consecutive columns with the same `part`; a part with
	// per-head columns gets the head pager), the residual arcs and the columns (lib/flow.ts: one per
	// stage, Q / K / V of an attention share one). Collapsed, it
	// shows only its last stage (its output) and no logit lens; sections where that changes nothing
	// get no toggle. With a logit lens (SECTION_VIEW), a last part shows every layer's probe prediction per row.
	import { flowColumns, leadStage, type FlowColumn } from '#lib/flow.ts';
	import { LAYOUT } from '#lib/layout.ts';
	import { PER_HEAD } from '#lib/renderers/index.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import type { Section } from '#lib/types.ts';
	import { SECTION_VIEW } from '#lib/view.ts';
	import LogitLensColumn from './LogitLensColumn.svelte';
	import QkvColumn from './QkvColumn.svelte';
	import StageColumn from './StageColumn.svelte';

	let { app, section }: { app: App; section: Section } = $props();

	const structure = $derived(app.manifest!.structure);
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
		const perHead = (c: FlowColumn) => c.kind === 'qkv' || PER_HEAD.has(c.stage.kind);
		return out.map((p) => ({ ...p, perHead: p.columns.some(perHead) }));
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
			const from = stage.kind === 'add_norm' ? stage.inputs?.x : undefined;
			if (!target || !from) return [];
			const source = from === 'input' ? { x: -8, width: 0 } : columns[from];
			if (!source) return [];
			return [{ id: stage.id, x1: source.x + source.width / 2, x2: target.x + target.width / 2 }];
		})
	);
	const ARC = LAYOUT.arc;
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
		<h2>{section.title}{section.per_layer ? ` ${app.layer}` : ''}</h2>
		{#if section.per_layer}
			<div class="pager">
				<button aria-label="Previous layer" disabled={app.layer === 0} onclick={() => (app.layer -= 1)}>‹</button>
				<span data-testid="layer">Layer {app.layer} / {structure.layers.count - 1}</span>
				<button aria-label="Next layer" disabled={app.layer === structure.layers.count - 1}
					onclick={() => (app.layer += 1)}>›</button>
			</div>
		{/if}
	</div>
	<div class="parts">
		{#each parts as part}
			<div class="part" data-part={part.title}>
				<div class="part-title">
					{#if part.title && !collapsed}<span class="name">{part.title}</span>{/if}
					{#if part.perHead}
						<span class="pager">
							<button aria-label="Previous head" disabled={app.head === 0} onclick={() => (app.head -= 1)}>‹</button>
							<span data-testid="head">Head {app.head} / {structure.layers.heads - 1}</span>
							<button aria-label="Next head" disabled={app.head === structure.layers.heads - 1}
								onclick={() => (app.head += 1)}>›</button>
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
				<div class="columns" style:margin-top="{ARC}px"><LogitLensColumn {app} /></div>
			</div>
		{/if}
	</div>
	<svg class="arcs" height={ARC} aria-hidden="true">
		<defs>
			<marker id="arrow-{section.id}" viewBox="0 0 6 6" refX="3" refY="5" markerWidth="6" markerHeight="6" orient="auto">
				<path d="M0 0 L3 6 L6 0" />
			</marker>
		</defs>
		{#each arcs as arc (arc.id)}
			<path class="arc" marker-end="url(#arrow-{section.id})"
				d="M {arc.x1} {ARC} C {arc.x1} 3, {arc.x2} 3, {arc.x2} {ARC - 2}" />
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
	.arc {
		fill: none;
		stroke: var(--muted);
		stroke-width: 1px;
	}
	marker path {
		fill: none;
		stroke: var(--muted);
	}
</style>
