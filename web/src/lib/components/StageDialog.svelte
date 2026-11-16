<script lang="ts">
	// The enlarged view of one stage: the same renderer with room for every row and column. A stage
	// with a breakdown shows the pinned row's computation (BreakdownMath), then its sub-steps, left to right, as wide row-aligned columns over
	// the rows listed in the flow. A Q / K / V column shows its three matrices side by side, and an
	// attention's probabilities are followed by what the flow leaves out (context, attention
	// output) over every row, rows aligned, with arrows at the pinned row. A column that steps of
	// its part fold into (lib/flow.ts: cell and token parts) shows them below, row-aligned, ending
	// in the stage itself. Views of one cell or token get a cell / token pager.
	import Tex from '#lib/viz/Tex.svelte';
	import { nr } from '#lib/numbering.ts';
	import { afterAttention, flowColumns } from '#lib/flow.ts';
	import { cellLabel, headCount, shapeKind, tokenLabel } from '#lib/structure.ts';
	import { heatmapSize } from '#lib/renderers/props.ts';
	import { PER_HEAD, RENDERERS } from '#lib/renderers/index.ts';
	import { PER_CELL, PER_TOKEN, ROW_ATTENTION } from '#lib/renderers/views.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { lineHeight } from '#lib/layout.ts';
	import { fill } from '#lib/tensor.ts';
	import BreakdownMath from './BreakdownMath.svelte';
	import { renderContext } from './context.ts';

	let { app }: { app: App } = $props();

	let dialog: HTMLDialogElement;
	const structure = $derived(app.manifest!.structure);
	const section = $derived(structure.sections.find((s) => s.id === app.expanded?.section));
	const stage = $derived(section?.stages.find((s) => s.id === app.expanded?.stage));
	const qkv = $derived.by(() => {
		const column = section && flowColumns(section.stages).find((c) => c.id === app.expanded?.stage);
		return column?.kind === 'qkv' ? [column.query, column.key, column.value] : null;
	});
	/** probabilities, context, attention output */
	const attention = $derived(
		section && stage?.kind === 'attention_probs' ? [stage, ...afterAttention(section.stages, stage)] : null
	);
	/** the steps that fold into this column, then the stage itself */
	const folded = $derived.by(() => {
		const column = section && flowColumns(section.stages).find((c) => c.id === app.expanded?.stage);
		if (column?.kind !== 'stage' || !column.folded.length) return [];
		// a vector stage ends its steps; an attention is shown whole above
		return ATTENTION_KINDS.has(column.stage.kind) ? column.folded : [...column.folded, column.stage];
	});
	const shown = $derived([...(stage ? [stage] : []), ...(stage?.breakdown ?? []), ...folded]);
	const kinds = $derived(section ? shown.map((s) => shapeKind(structure, section, s)) : []);
	const cells = $derived(app.cells);
	const names = $derived(app.dataset?.feature_names ?? []);
	const perCell = $derived(!!cells && kinds.some((k) => PER_CELL.has(k)));
	const perToken = $derived(!!cells && kinds.some((k) => PER_TOKEN.has(k)));
	const tokenCount = $derived(cells ? cells.readout + cells.count : 0);
	const heads = $derived(headCount(section));
	const head = $derived(app.headOf(section));
	const layer = $derived(section ? app.layerOf(section) : 0);
	const perHead = $derived(qkv !== null || kinds.some((k) => PER_HEAD.has(k)));
	const BREAKDOWN_SCALE = 2.5;
	/** stages drawn as a whole attention matrix */
	const ATTENTION_KINDS = new Set(['attention_scores', 'attention_probs', 'induced_attention', 'token_attention']);
	/** three matrices side by side */
	const QKV_SCALE = 0.3;
	/** context and attention output next to the probability matrix */
	const STEP_SCALE = 0.3;
	const ARROW = 36;

	$effect(() => {
		const open = !!(stage || qkv);
		if (open && !dialog.open) dialog.showModal();
		else if (!open && dialog.open) dialog.close();
	});
</script>

<dialog bind:this={dialog} class:wide={!!attention} onclose={() => (app.expanded = null)}
	aria-labelledby="stage-dialog-title">
	{#if section && app.result && (stage || qkv)}
		<header>
			<div>
				<h2 id="stage-dialog-title">
					{section.title}{section.per_layer ? ` ${nr(layer)}` : ''} · {stage?.title ??
						qkv!.map((s) => s.title).join(' / ')}
				</h2>
				{#if stage?.formula && !attention}<div class="formula"><Tex tex={stage.formula} /></div>{/if}
			</div>
			{#if perCell && cells}
				<div class="pager selector">
					<button aria-label="Previous cell" disabled={app.cellIndex === 0} onclick={() => app.selectCell(app.cellIndex - 1)}>‹</button>
					<span data-testid="dialog-cell" title={cellLabel(cells, app.cellIndex, names)}>{cellLabel(cells, app.cellIndex, names)}</span>
					<button aria-label="Next cell" disabled={app.cellIndex === cells.count - 1} onclick={() => app.selectCell(app.cellIndex + 1)}>›</button>
				</div>
			{/if}
			{#if perToken && cells}
				<div class="pager selector">
					<button aria-label="Previous token" disabled={app.token === 0} onclick={() => app.selectToken(app.token - 1)}>‹</button>
					<span data-testid="dialog-token" title={tokenLabel(cells, app.token, names)}>{tokenLabel(cells, app.token, names)}</span>
					<button aria-label="Next token" disabled={app.token === tokenCount - 1} onclick={() => app.selectToken(app.token + 1)}>›</button>
				</div>
			{/if}
			{#if perHead}
				<div class="pager">
					<button aria-label="Previous head" disabled={head === 0} onclick={() => app.setHead(section, head - 1)}>‹</button>
					<span>Head {nr(head)} / {heads}</span>
					<button aria-label="Next head" disabled={head === heads - 1} onclick={() => app.setHead(section, head + 1)}>›</button>
				</div>
			{/if}
			<button class="close" aria-label="Close" onclick={() => dialog.close()}>✕</button>
		</header>
		{#if qkv}
			<p class="hint">
				Every row's {qkv.map((s) => s.title.toLowerCase()).join(', ')} for head {nr(head)}. Hover a cell for its value;
				click a row to pin it.
			</p>
			<div class="matrices" data-testid="qkv">
				{#each qkv as sub (sub.id)}
					{@const SubRenderer = RENDERERS[sub.kind]}
					<div class="step" data-step={sub.id}>
						<div class="step-head">
							<div class="step-title">{sub.title}</div>
							<div class="formula"><Tex tex={sub.formula} /></div>
						</div>
						<SubRenderer tensor={app.result.outputs[fill(sub.output, layer)]} stage={sub}
							ctx={renderContext(app, true, QKV_SCALE, section)} />
					</div>
				{/each}
			</div>
		{:else if attention && attention.length > 1}
			{@const rows = app.result.rows}
			{@const height = heatmapSize(rows, rows).height}
			{@const y = ((app.focus + 0.5) / rows) * height}
			<p class="hint">
				Each row's attention over the train rows, then what it gathers: the context (P · V, head {nr(head)}) and
				the attention output (all heads), for every row. Hover a cell for its value; click a row to pin it.
			</p>
			<div class="attention" data-testid="attention-steps">
				{#each attention as sub, i (sub.id)}
					{@const SubRenderer = RENDERERS[sub.kind]}
					{#if i > 0}
						<svg class="row-arrow" width={ARROW} {height} style:grid-column={2 * i} aria-hidden="true">
							<path d="M 2 {y} L {ARROW - 2} {y}" />
							<path class="head" d="M {ARROW - 8} {y - 3.5} L {ARROW - 2} {y} L {ARROW - 8} {y + 3.5} z" />
						</svg>
					{/if}
					<div class="step-head" style:grid-column={2 * i + 1}>
						<div class="step-title">{sub.title}</div>
						<div class="formula"><Tex tex={sub.formula} /></div>
					</div>
					<div class="step" data-step={sub.id} style:grid-column={2 * i + 1}>
						<SubRenderer tensor={app.result.outputs[fill(sub.output, layer)]} stage={sub}
							ctx={renderContext(app, true, i === 0 ? 1 : STEP_SCALE, section)} />
					</div>
				{/each}
			</div>
		{:else if stage?.breakdown}
			{@const row = app.focus}
			{#if ROW_ATTENTION.has(stage.kind)}
				{@const Renderer = RENDERERS[stage.kind]}
				<div class="body attention-view">
					<Renderer tensor={app.result.outputs[fill(stage.output, layer)]} {stage} ctx={renderContext(app, true, 1, section)} />
				</div>
				<h3 class="steps-title">How it is computed</h3>
			{/if}
			<BreakdownMath steps={stage.breakdown}
				tensors={stage.breakdown.map((sub) => app.result!.outputs[fill(sub.output, layer)])}
				{row} selection={app.selection(section)} rowLabel="{row < app.result.trainSize ? 'train' : 'test'} row {nr(row)}" />
			<p class="hint">
				Each step for the rows listed in the flow (expand rows in the table to see more). Hover a value; click a
				row to pin it and show its computation above.
			</p>
			<div class="breakdown" data-testid="breakdown">
				<div class="labels" aria-hidden="true">
					{#each app.rowLines as line}
						<div style:height="{lineHeight(line)}px" class:border={line.kind === 'border'}
							class:pinned={line.kind === 'row' && line.row === app.focus}>
							{line.kind === 'row' ? nr(line.row) : line.kind === 'gap' ? '⋯' : ''}
						</div>
					{/each}
				</div>
				{#each stage.breakdown as sub, i (sub.id)}
					{#if i > 0}<span class="op" aria-hidden="true">→</span>{/if}
					{@const SubRenderer = RENDERERS[sub.kind]}
					<div class="step" data-step={sub.id}>
						<div class="step-head">
							<div class="step-title">{sub.title}</div>
							<div class="formula"><Tex tex={sub.formula} /></div>
						</div>
						<SubRenderer tensor={app.result.outputs[fill(sub.output, layer)]} stage={sub}
							ctx={renderContext(app, false, BREAKDOWN_SCALE, section)} />
					</div>
				{/each}
			</div>
		{:else if stage}
			{@const Renderer = RENDERERS[stage.kind]}
			{@const tensor = app.result.outputs[fill(stage.output, layer)]}
			<p class="hint">
				Hover a cell for its value. Click a row to pin it (▸ marks the pinned row); the line marks the split
				between train rows (above / left) and test rows.
			</p>
			<div class="body">
				<Renderer {tensor} {stage} ctx={renderContext(app, true, 1, section)} />
			</div>
		{/if}
		{#if folded.length}
			<h3 class="steps-title">How it is computed</h3>
			<p class="hint">
				The steps this column stands for in the flow, for the rows listed there. Hover a value; click a row to pin it.
			</p>
			<div class="breakdown" data-testid="folded">
				<div class="labels" aria-hidden="true">
					{#each app.rowLines as line}
						<div style:height="{lineHeight(line)}px" class:border={line.kind === 'border'}
							class:pinned={line.kind === 'row' && line.row === app.focus}>
							{line.kind === 'row' ? nr(line.row) : line.kind === 'gap' ? '⋯' : ''}
						</div>
					{/each}
				</div>
				{#each folded as sub, i (sub.id)}
					{#if i > 0}<span class="op" aria-hidden="true">→</span>{/if}
					{@const SubRenderer = RENDERERS[sub.kind]}
					<div class="step" data-step={sub.id}>
						<div class="step-head">
							<div class="step-title">{sub.title}</div>
							<div class="formula"><Tex tex={sub.formula} /></div>
						</div>
						<SubRenderer tensor={app.result.outputs[fill(sub.output, layer)]} stage={sub}
							ctx={renderContext(app, false, BREAKDOWN_SCALE, section)} />
					</div>
				{/each}
			</div>
		{/if}
	{/if}
</dialog>

<style>
	dialog {
		border: 1px solid var(--border);
		border-radius: 10px;
		background: var(--surface-raised);
		color: var(--text);
		padding: 16px 20px 20px 32px;
		/* as wide as its content needs (formulas stay on one line), up to the window */
		max-width: calc(100vw - 32px);
		max-height: calc(100vh - 32px);
	}
	dialog::backdrop {
		background: rgb(0 0 0 / 0.4);
	}
	header {
		display: flex;
		align-items: flex-start;
		gap: 16px;
	}
	header > div:first-child {
		flex: 1;
	}
	h2 {
		margin: 0;
		font-size: 16px;
	}
	.formula {
		font: 12px var(--mono);
		color: var(--muted);
		white-space: nowrap;
	}
	.pager {
		display: flex;
		gap: 6px;
		align-items: center;
		font-weight: 600;
	}
	.selector span {
		max-width: 260px;
		overflow: hidden;
		text-overflow: ellipsis;
		white-space: nowrap;
		font-weight: 400;
	}
	.close {
		border: none;
		background: none;
		color: var(--muted);
		font-size: 16px;
		cursor: pointer;
	}
	.hint {
		font-size: 12px;
		color: var(--muted);
		margin: 6px 0 12px;
	}
	dialog.wide {
		max-width: calc(100vw - 32px);
	}
	.attention {
		display: grid;
		grid-template-rows: auto auto;
		column-gap: 4px;
		align-items: start;
		overflow-x: auto;
	}
	.attention .step-head {
		grid-row: 1;
	}
	.attention .step,
	.row-arrow {
		grid-row: 2;
	}
	.row-arrow {
		overflow: visible;
	}
	.row-arrow path {
		fill: none;
		stroke: var(--series-1);
		stroke-width: 1.5px;
	}
	.row-arrow .head {
		fill: var(--series-1);
		stroke: none;
	}
	.matrices {
		display: flex;
		gap: 20px;
		align-items: flex-start;
		overflow-x: auto;
	}
	.body {
		display: grid;
		gap: 6px;
	}
	.breakdown {
		display: flex;
		align-items: flex-start;
		gap: 8px;
		overflow-x: auto;
		padding-bottom: 4px;
	}
	.labels {
		margin-top: 40px;
		font-size: 11px;
		color: var(--muted);
		font-variant-numeric: tabular-nums;
		text-align: right;
		min-width: 20px;
	}
	.labels > div {
		display: flex;
		align-items: center;
		justify-content: flex-end;
	}
	.labels .border {
		background: linear-gradient(var(--accent), var(--accent)) center / 100% 2px no-repeat;
	}
	.labels .pinned {
		color: var(--text);
		font-weight: 600;
	}
	.step-head {
		height: 40px;
		/* a tall formula (fractions) may reach into the gap above the strips, never get clipped */
		overflow: visible;
	}
	.step-title {
		font-size: 12px;
		font-weight: 600;
		white-space: nowrap;
	}
	.step .formula {
		font-size: 11px;
		white-space: nowrap;
	}
	.op {
		color: var(--muted);
		margin-top: 40px;
		align-self: center;
	}
	.attention-view {
		margin-bottom: 16px;
	}
	.steps-title {
		font-size: 13px;
		margin: 8px 0;
	}
</style>
