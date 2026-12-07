<script lang="ts">
	// The guided tour on screen (lib/tour/tour.svelte.ts runs it): the page dimmed around the spotlighted element
	// (clicks pass through only there: the dimmed path's hole) and a card beside it with the step's text, its
	// references and the controls. Arrow keys step, Esc ends the tour; a click on the card's text finishes the
	// running animation. The tour leaves keys alone while a dialog is open or a form control has the focus.
	import { nr } from '#lib/numbering.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import { at } from '#lib/tensor.ts';
	import { SETUP_STEPS, SPEEDS } from '#lib/tour/plan.ts';
	import { SETUP, SOURCE_LABEL, TASK_TEXT, WAITING } from '#lib/tour/texts.ts';
	import type { Tour } from '#lib/tour/tour.svelte.ts';
	import type { Task } from '#lib/types.ts';
	import { MODULE_TITLE } from '#lib/view.ts';
	import { formatR2 } from '#lib/viz/target.ts';

	let { app, tour }: { app: App; tour: Tour } = $props();

	const TASK_TITLES: Record<Task, string> = { classification: 'Classification', regression: 'Regression' };
	/** space between the spotlighted element and the dimmed page, and between it and the card */
	const PAD = 6;
	const MARGIN = 16;

	let innerWidth = $state(1024);
	let innerHeight = $state(768);
	let cardWidth = $state(380);
	let cardHeight = $state(240);

	const step = $derived(tour.step);
	const hole = $derived(
		tour.rect && {
			left: tour.rect.left - PAD,
			top: tour.rect.top - PAD,
			width: tour.rect.width + 2 * PAD,
			height: tour.rect.height + 2 * PAD
		}
	);
	const dim = $derived(
		`M0 0H${innerWidth}V${innerHeight}H0Z` +
			(hole ? `M${hole.left} ${hole.top}h${hole.width}v${hole.height}h${-hole.width}Z` : '')
	);

	/** right of the spotlight, else left, below, above, else the bottom right corner (of its visible part) */
	const place = $derived.by(() => {
		const w = cardWidth;
		const h = cardHeight;
		const fallback = { left: innerWidth - w - MARGIN, top: innerHeight - h - MARGIN };
		if (!hole) return fallback;
		const left = Math.max(hole.left, 0);
		const right = Math.min(hole.left + hole.width, innerWidth);
		const top = Math.max(hole.top, 0);
		const bottom = Math.min(hole.top + hole.height, innerHeight);
		const clampTop = (y: number) => Math.min(Math.max(y, MARGIN), innerHeight - h - MARGIN);
		const clampLeft = (x: number) => Math.min(Math.max(x, MARGIN), innerWidth - w - MARGIN);
		if (right + MARGIN + w <= innerWidth - MARGIN) return { left: right + MARGIN, top: clampTop(top) };
		if (left - MARGIN - w >= MARGIN) return { left: left - MARGIN - w, top: clampTop(top) };
		if (bottom + MARGIN + h <= innerHeight - MARGIN) return { left: clampLeft(left), top: bottom + MARGIN };
		if (top - MARGIN - h >= MARGIN) return { left: clampLeft(left), top: top - MARGIN - h };
		return fallback;
	});

	const structure = $derived(app.manifest?.structure);
	const title = $derived.by(() => {
		if (step.kind === 'section') return step.section.title;
		return SETUP[step.kind].title;
	});
	const kicker = $derived(step.kind === 'section' ? MODULE_TITLE[step.section.module] : step.kind === 'wrapup' || step.kind === 'input' ? 'Forward pass' : 'Setup');
	const text = $derived.by(() => {
		if (step.kind !== 'section') return SETUP[step.kind].text;
		return step.section.explanation ?? structure?.modules[step.section.module]?.description ?? '';
	});

	/** the forward pass needs the model's result on this input */
	const waiting = $derived.by(() => {
		if (tour.index + 1 < SETUP_STEPS || tour.ready || tour.index === tour.steps.length - 1) return '';
		if (app.status === 'error') return WAITING.error;
		if (app.status === 'loading') {
			const { loaded, total } = app.progress;
			return total ? `${WAITING.loading} ${Math.round((100 * loaded) / total)}%` : WAITING.loading;
		}
		return app.inputProblem || WAITING.running;
	});

	/** the wrap-up's score: the final decoder's test accuracy, or R² */
	const score = $derived.by(() => {
		const result = app.result;
		const final = structure?.final;
		if (!result || !final) return '';
		if ('accuracy' in final) {
			const v = at(result.outputs[final.accuracy], 0);
			return Number.isNaN(v) ? '' : `On this sample it gets ${(100 * v).toFixed(0)}% of the test rows right.`;
		}
		const v = at(result.outputs[final.r2], 0);
		return Number.isNaN(v) ? '' : `On this sample its test R² is ${formatR2(v)}.`;
	});

	const last = $derived(tour.index === tour.steps.length - 1);
	const reachable = (i: number) => i < SETUP_STEPS || tour.ready;

	function key(event: KeyboardEvent) {
		if (!tour.active || document.querySelector('dialog[open]')) return;
		const target = event.target as Element | null;
		if (target?.closest('input, select, textarea, [contenteditable]')) return;
		if (event.key === 'ArrowRight') tour.next();
		else if (event.key === 'ArrowLeft') tour.back();
		else if (event.key === 'Escape') tour.exit();
		else return;
		event.preventDefault();
	}

	/** a click on the card (not on a control or a link) finishes the running animation */
	function cardClick(event: MouseEvent) {
		if (!(event.target as Element).closest('button, a')) tour.skip();
	}
</script>

<svelte:window bind:innerWidth bind:innerHeight onkeydown={key} />

{#if tour.active}
	<svg class="dim" width={innerWidth} height={innerHeight} aria-hidden="true">
		<path d={dim} fill-rule="evenodd" />
		{#if hole}
			<rect class="ring" x={hole.left} y={hole.top} width={hole.width} height={hole.height} rx="6" />
		{/if}
	</svg>
	{#if tour.computing}
		{@const c = tour.computing}
		<!-- the attention cell being computed and where its inputs come from -->
		<svg class="computing" width={innerWidth} height={innerHeight} aria-hidden="true" data-testid="tour-computing">
			<defs>
				{#each ['query', 'key', 'softmax'] as tone}
					<marker id="tour-head-{tone}" class={tone} viewBox="0 0 8 8" refX="7" refY="4" markerWidth="7" markerHeight="7"
						orient="auto" markerUnits="userSpaceOnUse"><path d="M0 0.5 L8 4 L0 7.5 z" /></marker>
				{/each}
			</defs>
			{#if c.source}
				<rect class="source" x={c.source.left - 1} y={c.source.top - 1} width={c.source.width + 2} height={c.source.height + 2} />
			{/if}
			{#each c.arrows as arrow}
				<path class="halo" d={arrow.d} />
				<path class="arrow {arrow.tone}" d={arrow.d} marker-end="url(#tour-head-{arrow.tone})" />
			{/each}
			<rect class="cell" x={c.cell.left - 1.5} y={c.cell.top - 1.5} width={c.cell.width + 3} height={c.cell.height + 3} />
		</svg>
	{/if}
	<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
	<div
		class="card"
		role="dialog"
		tabindex="-1"
		aria-modal="false"
		aria-labelledby="tour-title"
		data-testid="tour-card"
		data-step={step.kind === 'section' ? step.section.id : step.kind}
		bind:clientWidth={cardWidth}
		bind:clientHeight={cardHeight}
		style:left="{place.left}px"
		style:top="{place.top}px"
		onclick={cardClick}
	>
		<header>
			<span class="kicker">{kicker}</span>
			<span class="count">{nr(tour.index)} / {tour.steps.length}</span>
			<button class="close" aria-label="End the tour" title="End the tour (Esc)" onclick={() => tour.exit()}>×</button>
		</header>
		<h2 id="tour-title">{title}</h2>
		<p>{text}</p>

		{#if step.kind === 'task'}
			<ul class="options">
				{#each app.tasks as task (task)}
					<li class:current={task === app.task}><b>{TASK_TITLES[task]}</b> {TASK_TEXT[task]}</li>
				{/each}
			</ul>
		{:else if step.kind === 'model'}
			<ul class="options">
				{#each app.taskModels as model (model.name)}
					<li class:current={model.name === app.manifest?.model}><b>{model.title}</b> {model.summary ?? ''}</li>
				{/each}
			</ul>
		{:else if step.kind === 'dataset' && app.dataset}
			<ul class="options"><li class="current"><b>{app.dataset.title}</b> {app.dataset.description}</li></ul>
		{:else if step.kind === 'wrapup' && score}
			<p class="score" data-testid="tour-score">{score}</p>
		{/if}

		{#if step.kind === 'section' && step.section.references?.length}
			<ul class="refs" aria-label="References">
				{#each step.section.references as ref (ref.label)}
					<li>
						<a href={ref.url} target="_blank" rel="noreferrer">
							<span class="source">{SOURCE_LABEL[ref.source]}</span>{ref.label} ↗
						</a>
					</li>
				{/each}
			</ul>
		{/if}

		{#if waiting}<p class="waiting" role="status">{waiting}</p>{/if}

		<nav class="dots" aria-label="Tour steps">
			{#each tour.steps as s, i}
				<button
					class="dot"
					class:done={i < tour.index}
					class:current={i === tour.index}
					disabled={!reachable(i)}
					aria-label="Step {nr(i)}: {s.kind === 'section' ? s.section.title : SETUP[s.kind].title}"
					aria-current={i === tour.index ? 'step' : undefined}
					onclick={() => tour.goto(i)}
				></button>
			{/each}
		</nav>

		<footer>
			<button onclick={() => tour.back()} disabled={tour.index === 0}>‹ Back</button>
			<button class="play" aria-pressed={tour.playing} onclick={() => tour.togglePlay()}
				title="Move on by itself after each step">{tour.playing ? '❚❚ Pause' : '▶ Play'}</button>
			<span class="speeds" role="group" aria-label="Animation speed">
				{#each SPEEDS as speed}
					<button class:on={tour.speed === speed} aria-pressed={tour.speed === speed}
						onclick={() => tour.setSpeed(speed)}>{speed}×</button>
				{/each}
			</span>
			<span class="spacer"></span>
			{#if tour.animating}<button class="skip" onclick={() => tour.skip()} title="Show the whole step">Skip</button>{/if}
			<button class="next" onclick={() => tour.next()} disabled={!last && !tour.canNext}>
				{last ? 'Finish' : 'Next ›'}
			</button>
		</footer>
	</div>
{/if}

<style>
	.dim {
		position: fixed;
		inset: 0;
		z-index: 90;
		pointer-events: none;
	}
	.dim path {
		fill: rgb(0 0 0 / 0.45);
		/* the dimmed page takes the clicks; the hole lets them through to the spotlighted element */
		pointer-events: fill;
	}
	.computing {
		position: fixed;
		inset: 0;
		z-index: 91;
		pointer-events: none;
		overflow: visible;
	}
	.computing .halo {
		fill: none;
		stroke: var(--bg);
		stroke-width: 4.5px;
		stroke-linecap: round;
	}
	.computing .arrow {
		stroke-width: 2px;
	}
	.computing .query {
		stroke: var(--series-2);
		fill: var(--series-2);
	}
	.computing .key {
		stroke: var(--series-1);
		fill: var(--series-1);
	}
	.computing .softmax {
		stroke: var(--text);
		fill: var(--text);
	}
	.computing path.arrow {
		fill: none;
	}
	.computing marker path {
		stroke: none;
	}
	.computing .cell {
		fill: none;
		stroke: var(--text);
		stroke-width: 1.5px;
	}
	.computing .source {
		fill: none;
		stroke: var(--text);
		stroke-width: 1px;
		stroke-dasharray: 3 2;
	}
	.ring {
		fill: none;
		stroke: var(--accent);
		stroke-width: 2px;
	}
	.card {
		position: fixed;
		z-index: 95;
		box-sizing: border-box;
		width: min(380px, calc(100vw - 32px));
		max-height: calc(100vh - 32px);
		overflow-y: auto;
		padding: 12px 14px 10px;
		background: var(--surface-raised);
		color: var(--text);
		border: 1px solid var(--border);
		border-radius: 10px;
		box-shadow: 0 10px 30px rgb(0 0 0 / 0.25);
		font-size: 13px;
		line-height: 1.45;
		transition:
			left 0.25s ease,
			top 0.25s ease;
	}
	@media (prefers-reduced-motion: reduce) {
		.card {
			transition: none;
		}
	}
	header {
		display: flex;
		align-items: center;
		gap: 8px;
		font-size: 11px;
		color: var(--muted);
	}
	.kicker {
		font-weight: 600;
		letter-spacing: 0.08em;
		text-transform: uppercase;
	}
	.count {
		margin-left: auto;
		font-variant-numeric: tabular-nums;
	}
	.close {
		all: unset;
		cursor: pointer;
		font-size: 18px;
		line-height: 1;
		padding: 0 2px;
		color: var(--muted);
	}
	.close:hover,
	.close:focus-visible {
		color: var(--text);
	}
	h2 {
		margin: 4px 0 6px;
		font-size: 16px;
	}
	p {
		margin: 0 0 8px;
	}
	.options {
		margin: 0 0 8px;
		padding: 0;
		list-style: none;
		display: flex;
		flex-direction: column;
		gap: 4px;
	}
	.options li {
		padding: 4px 8px;
		border-radius: 6px;
		border: 1px solid transparent;
		color: var(--muted);
	}
	.options li b {
		color: var(--text);
	}
	.options li.current {
		border-color: var(--accent);
		background: var(--band-pin);
		color: var(--text);
	}
	.score {
		font-weight: 600;
	}
	.refs {
		margin: 0 0 8px;
		padding: 0;
		list-style: none;
		display: flex;
		flex-wrap: wrap;
		gap: 4px;
	}
	.refs a {
		display: inline-flex;
		align-items: baseline;
		gap: 5px;
		padding: 2px 8px;
		border: 1px solid var(--border);
		border-radius: 999px;
		font-size: 11.5px;
		color: var(--accent);
		text-decoration: none;
	}
	.refs a:hover,
	.refs a:focus-visible {
		border-color: var(--accent);
	}
	.source {
		font-size: 10px;
		font-weight: 600;
		text-transform: uppercase;
		letter-spacing: 0.05em;
		color: var(--muted);
	}
	.waiting {
		color: var(--muted);
		font-style: italic;
	}
	.dots {
		display: flex;
		flex-wrap: wrap;
		gap: 4px;
		margin: 4px 0 10px;
	}
	.dot {
		all: unset;
		width: 8px;
		height: 8px;
		border-radius: 50%;
		background: var(--border);
		cursor: pointer;
	}
	.dot.done {
		background: var(--muted);
	}
	.dot.current {
		background: var(--accent);
		box-shadow: 0 0 0 2px var(--band-pin);
	}
	.dot:disabled {
		cursor: default;
		opacity: 0.5;
	}
	.dot:focus-visible {
		outline: 2px solid var(--accent);
		outline-offset: 2px;
	}
	footer {
		display: flex;
		align-items: center;
		gap: 6px;
	}
	.spacer {
		flex: 1;
	}
	.speeds {
		display: inline-flex;
	}
	.speeds button {
		padding: 1px 6px;
		border-radius: 0;
		font-variant-numeric: tabular-nums;
	}
	.speeds button:first-child {
		border-radius: 4px 0 0 4px;
	}
	.speeds button:last-child {
		border-radius: 0 4px 4px 0;
	}
	.speeds button.on {
		background: var(--accent);
		color: var(--bg);
		border-color: var(--accent);
	}
	.next {
		font-weight: 600;
	}
</style>
