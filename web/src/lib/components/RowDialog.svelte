<script lang="ts">
	// How one stage computed one row (opened by clicking a strip in the flow): the row's inputs, the
	// steps of the stage's breakdown, and its outputs, left to right like the flow. Every vector is
	// one column of colors, top = first dimension (the flow column's scale and domain, explained by a
	// legend below; hover a cell for its value); all columns share one height that fits the window.
	// Clicking an input shows how it was computed in turn; ‹ / › (or ↑ / ↓) step through the rows.
	// A decoder (logit-lens probe or the final prediction) gets ReadoutView instead.
	import Tex from '#lib/viz/Tex.svelte';
	import { nr } from '#lib/numbering.ts';
	import { rowComputation, type Term } from '#lib/rowview.ts';
	import { TRAIN_ROW_NOTE } from '#lib/renderers/props.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import type { MatrixView } from '#lib/tensor.ts';
	import ClassLegend from '#lib/viz/ClassLegend.svelte';
	import { classColor } from '#lib/viz/colors.ts';
	import { formatValue } from '#lib/viz/domain.ts';
	import Heatmap from '#lib/viz/Heatmap.svelte';
	import ReadoutView from './ReadoutView.svelte';
	import RegressionReadout from './RegressionReadout.svelte';
	import { formatTarget } from '#lib/viz/target.ts';
	import SpectrumLegend from '#lib/viz/SpectrumLegend.svelte';
	import { theme } from '#lib/viz/theme.svelte.ts';
	import Tooltip from '#lib/viz/Tooltip.svelte';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';

	let { app }: { app: App } = $props();

	/** width of a vector column */
	const COLUMN_W = 28;
	/** room the dialog needs around the columns: header, hint, titles, legends */
	const CHROME_H = 350;

	let innerHeight = $state(1000);
	/** the columns' shared height: fits the window */
	const height = $derived(Math.max(200, Math.min(720, innerHeight - CHROME_H)));

	let dialog: HTMLDialogElement;
	const row = $derived(app.focus);
	const trainSize = $derived(app.result!.trainSize);
	const train = $derived(row < trainSize);
	const rowLabel = $derived(`${train ? 'train' : 'test'} row ${nr(row)}`);
	const computation = $derived(
		app.inspected &&
			rowComputation(app.inspected, {
				structure: app.manifest!.structure,
				outputs: app.result!.outputs,
				selection: app.selection(app.targetSection(app.inspected)),
				trainSize,
				features: app.rows,
				featureNames: app.dataset!.feature_names
			})
	);
	const perHead = $derived(
		!!computation && [...computation.inputs, ...computation.steps, ...computation.outputs].some((t) => t.perHead)
	);
	const groups = $derived(
		computation
			? [
					{ id: 'input', title: computation.inputs.length > 1 ? 'Inputs' : 'Input', terms: computation.inputs },
					{ id: 'step', title: 'Steps', terms: computation.steps },
					{ id: 'output', title: computation.outputs.length > 1 ? 'Outputs' : 'Output', terms: computation.outputs }
				].filter((g) => g.terms.length > 0)
			: []
	);
	const classNames = $derived(app.dataset!.class_names);

	$effect(() => {
		const open = !!computation;
		if (open && !dialog.open) dialog.showModal();
		else if (!open && dialog.open) dialog.close();
	});

	/** the pinned row's values as one column: canvas row d = dimension d */
	const column = (view: MatrixView): MatrixView => ({ rows: view.cols, cols: 1, get: (d) => view.get(row, d) });

	function key(event: KeyboardEvent) {
		const delta = event.key === 'ArrowUp' ? -1 : event.key === 'ArrowDown' ? 1 : 0;
		if (!delta) return;
		event.preventDefault();
		app.step(delta);
	}

	function upstream(term: Term) {
		if (term.source) app.inspect(row, term.source);
	}
</script>

<svelte:window bind:innerHeight />

{#snippet values(term: Term, height: number)}
	{@const value = term.value}
	{#if value.kind === 'vector'}
		{@const view = column(value.view)}
		{@const colors = value.colors ? column(value.colors) : view}
		<div class="cells" style:height="{height}px">
			<Heatmap view={colors} kind={value.scale} domain={value.domain} width={COLUMN_W}
				height={view.rows === 1 ? COLUMN_W : height} separateRows={view.rows > 1 && view.rows <= 64}
				describe={(d) => [`${term.title}, ${value.colName(d)}`, formatValue(view.get(d, 0))]}
				onpick={term.source ? () => upstream(term) : undefined}
				label="{term.title} of {rowLabel}: {view.rows} values" />
		</div>
		<div class="foot">
			<span class="count">{view.rows === 1 ? 'one value' : `${view.rows} values`}</span>
			{#if value.colors}
				<span class="count">colors: this row's lowest → highest</span>
			{:else}
				<SpectrumLegend kind={value.scale} domain={value.domain} width={112} />
			{/if}
		</div>
	{:else if value.kind === 'classes'}
		<div class="cells" style:height="{height}px">
			<div class="classes" style:width="{COLUMN_W}px" role="img" aria-label="{term.title} of {rowLabel}">
				{#each classNames as name, k}
					{@const p = value.view.get(row, k)}
					<span
						style:flex-grow={p}
						style:background={classColor(k, theme.dark)}
						onpointermove={(e) => tooltip.show(e, [name, `${(100 * p).toFixed(1)}%`])}
						onpointerleave={() => tooltip.hide()}
						role="presentation"
					></span>
				{/each}
			</div>
		</div>
		<div class="foot">
			{#if train}<span class="count">{TRAIN_ROW_NOTE}</span>{/if}
			<ClassLegend names={classNames} />
		</div>
	{:else if value.kind === 'none'}
		<div class="cells none" style:height="{height}px" style:width="{COLUMN_W}px">{value.note}</div>
		<div class="foot"></div>
	{:else if value.kind === 'mask'}
		<div class="cells" style:height="{height}px">
			<div class="mask" style:width="{COLUMN_W}px" style:height="{Math.min(height, value.view.cols * COLUMN_W)}px">
				{#each { length: value.view.cols } as _, c}
					{@const kept = value.view.get(0, c) !== 0}
					{@const name = app.dataset!.feature_names[c] ?? `feature ${c}`}
					<span
						class:dropped={!kept}
						onpointermove={(e) => tooltip.show(e, [name, kept ? 'kept' : 'dropped: constant on the train rows'])}
						onpointerleave={() => tooltip.hide()}
						role="presentation"
					></span>
				{/each}
			</div>
		</div>
		<div class="foot">
			<span class="count">the same for every row</span>
			<div class="mask-legend"><span class="key"></span> kept <span class="key dropped"></span> dropped</div>
		</div>
	{:else if app.dataset!.task === 'regression'}
		{@const v = app.labels[row]}
		<div class="cells" style:height="{height}px">
			<span class="swatch" style:width="{COLUMN_W}px" style:height="{COLUMN_W}px"
				style:background={app.targetScale.color(v, theme.dark)}></span>
		</div>
		<div class="foot">
			<span class="label">{formatTarget(v)}</span>
			<span class="count">{train ? 'part of the input' : 'test row: not seen by the model, only used for R² and RMSE'}</span>
		</div>
	{:else}
		{@const k = app.labels[row]}
		<div class="cells" style:height="{height}px">
			<span class="swatch" style:width="{COLUMN_W}px" style:height="{COLUMN_W}px"
				style:background={classColor(k, theme.dark)}></span>
		</div>
		<div class="foot">
			<span class="label">{classNames[k]}</span>
			<span class="count">{train ? 'part of the input' : 'test row: not seen by the model, only used for the accuracy'}</span>
		</div>
	{/if}
{/snippet}

{#snippet termColumn(term: Term, group: string, height: number)}
	<div class="term" data-term={term.id} data-group={group}>
		{#if term.source}
			<button class="name link" title="Show how {term.title} was computed for this row" onclick={() => upstream(term)}>
				<span class="title">{term.title} <span class="up" aria-hidden="true">↖</span></span>
				<span class="origin">{term.origin}</span>
			</button>
		{:else}
			<div class="name">
				<span class="title">{term.title}</span>
				{#if term.formula}<span class="formula"><Tex tex={term.formula} /></span>{/if}
				<span class="origin">{term.origin}</span>
			</div>
		{/if}
		{@render values(term, height)}
	</div>
{/snippet}

<dialog bind:this={dialog} onclose={() => (app.inspected = null)} onkeydown={key} aria-labelledby="row-dialog-title"
	data-testid="row-dialog">
	{#if computation}
		<header>
			<div>
				<h2 id="row-dialog-title">{computation.title}</h2>
				<div class="sub">{train ? 'Train' : 'Test'} row {nr(row)}{perHead ? ` · head ${nr(app.headOf(app.targetSection(app.inspected!)))}` : ''}</div>
			</div>
			<div class="pager">
				<button aria-label="Previous row" disabled={row === 0} onclick={() => app.step(-1)}>‹</button>
				<span data-testid="row-dialog-row">Row {nr(row)}</span>
				<button aria-label="Next row" disabled={row === app.result!.rows - 1} onclick={() => app.step(1)}>›</button>
			</div>
			<button class="close" aria-label="Close" onclick={() => dialog.close()}>✕</button>
		</header>
		<p class="hint">
			{#if computation.readout}
				How the decoder turns this row's vector into a prediction, then what every layer's decoder reads from the
				same row. Hover for the numbers; ↑ / ↓ step through the rows.
			{:else}
				Each value of this row is one colored cell, the first dimension on top; hover a cell for its number. Click
				an input to see how it was computed. ↑ / ↓ step through the rows.
			{/if}
		</p>
		{#if computation.readout}
			{@const decoderInput = computation.inputs[0]}
			{#snippet readoutInput(h: number)}{@render termColumn(decoderInput, 'input', h)}{/snippet}
			{#if computation.readout.task === 'regression'}
				<RegressionReadout readout={computation.readout} {row} {train} label={app.labels[row]} scale={app.targetScale}
					dims={decoderInput.value.kind === 'vector' ? decoderInput.value.view.cols : 0} input={readoutInput}
					show={(target) => app.inspect(row, target)} />
			{:else}
				<ReadoutView readout={computation.readout} {row} {train} label={app.labels[row]} {classNames}
					dims={decoderInput.value.kind === 'vector' ? decoderInput.value.view.cols : 0} input={readoutInput}
					show={(target) => app.inspect(row, target)} />
			{/if}
		{:else}
		<div class="flow">
			{#each groups as group, i (group.id)}
				{#if i > 0}<div class="arrow" aria-hidden="true" style:margin-top="{height / 2}px">→</div>{/if}
				<section class="group">
					<h3>{group.title}</h3>
					<div class="terms">
						{#each group.terms as term (term.id)}{@render termColumn(term, group.id, height)}{/each}
					</div>
				</section>
			{/each}
		</div>
		{/if}
		<Tooltip />
	{/if}
</dialog>

<style>
	dialog {
		border: 1px solid var(--border);
		border-radius: 10px;
		background: var(--surface-raised);
		color: var(--text);
		padding: 16px 20px 20px;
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
	.sub {
		font-size: 12px;
		color: var(--muted);
	}
	.pager {
		display: flex;
		gap: 6px;
		align-items: center;
		font-weight: 600;
		font-variant-numeric: tabular-nums;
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
	.flow {
		display: flex;
		align-items: flex-start;
		gap: 12px;
		overflow-x: auto;
		padding-bottom: 4px;
	}
	.arrow {
		/* below the group title and the term heads */
		padding-top: calc(22px + 84px);
		color: var(--muted);
		font-size: 18px;
		transform: translateY(-50%);
	}
	h3 {
		margin: 0 0 6px;
		font-size: 11px;
		font-weight: 600;
		text-transform: uppercase;
		letter-spacing: 0.04em;
		color: var(--muted);
		border-bottom: 1px solid var(--border);
		height: 16px;
	}
	.terms {
		display: flex;
		gap: 10px;
	}
	.term {
		/* at least the value column; wider when a formula (on one line) needs it, the other text wraps */
		width: min-content;
		min-width: 112px;
		display: flex;
		flex-direction: column;
		gap: 6px;
	}
	/* the head: same height in every column, so the cell columns start level */
	.name {
		height: 84px;
		display: flex;
		flex-direction: column;
		gap: 1px;
		overflow: hidden;
	}
	.link {
		all: unset;
		box-sizing: border-box;
		height: 84px;
		display: flex;
		flex-direction: column;
		gap: 1px;
		cursor: pointer;
		border-radius: 4px;
	}
	.link:hover .title,
	.link:focus-visible .title {
		color: var(--accent);
	}
	.link:focus-visible {
		outline: 2px solid var(--accent);
	}
	.title {
		font-size: 13px;
		font-weight: 600;
	}
	.up {
		color: var(--muted);
		font-weight: 400;
	}
	.formula {
		font: 11px var(--mono);
		color: var(--text);
		white-space: nowrap;
	}
	.origin {
		font-size: 11px;
		color: var(--muted);
	}
	.cells {
		display: flex;
		align-items: flex-start;
	}
	.foot {
		display: flex;
		flex-direction: column;
		gap: 4px;
	}
	.count {
		font-size: 11px;
		color: var(--muted);
	}
	.classes {
		display: flex;
		flex-direction: column;
		gap: 1px;
		height: 100%;
	}
	.classes span {
		flex-basis: 0;
		min-height: 0;
		border-radius: 2px;
	}
	.mask {
		display: flex;
		flex-direction: column;
		gap: 1px;
	}
	.mask span,
	.key {
		flex: 1;
		border-radius: 2px;
		background: color-mix(in srgb, var(--good) 40%, transparent);
	}
	.mask span.dropped,
	.key.dropped {
		background: repeating-linear-gradient(135deg, var(--danger) 0 2px, transparent 2px 5px);
	}
	.mask-legend {
		display: flex;
		align-items: center;
		gap: 4px;
		font-size: 10px;
		color: var(--muted);
	}
	.key {
		display: inline-block;
		flex: none;
		width: 12px;
		height: 10px;
	}
	.label {
		font-size: 13px;
	}
	.swatch {
		border-radius: 2px;
	}
</style>
