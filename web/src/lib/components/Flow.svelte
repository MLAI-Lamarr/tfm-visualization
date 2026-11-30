<script lang="ts">
	// The forward pass left to right: the input table, then the manifest's structure sections,
	// grouped under one bar per module (Input / Compression / ICL / Output; hover: what it does here). Every column stacks the same lines (lib/layout.ts), and bands behind the columns
	// carry each row across the flow; the hovered and pinned rows are highlighted. A click on a row's
	// band where nothing else takes it (between columns, in the table) pins the row, one on a
	// gap's band shows or hides its rows (like its button in the table); hovering a band highlights its row.
	import { HEADER_HEIGHT, lineHeight } from '#lib/layout.ts';
	import type { App } from '#lib/state/app.svelte.ts';
	import FlowSection from './FlowSection.svelte';
	import { bandAt, type BandHit } from '#lib/bands.ts';
	import InputTable from './InputTable.svelte';
	import RowDialog from './RowDialog.svelte';
	import StageDialog from './StageDialog.svelte';
	import { MODULE_TITLE, moduleGroups } from '#lib/view.ts';
	import { tooltip } from '#lib/viz/tooltip.svelte.ts';

	let { app }: { app: App } = $props();

	/** elements that handle their own clicks, or areas without row bands */
	const OWN_CLICKS =
		'button, a, input, select, textarea, canvas, svg, [role="slider"], [role="img"], [role="presentation"], [data-no-bands], [data-split-handle]';

	/** the band under a pointer event, unless an element on top handles the event itself */
	function band(event: MouseEvent): BandHit | null {
		const target = event.target as Element;
		return target.closest(OWN_CLICKS) ? null : bandAt(event.clientX, event.clientY);
	}

	/** the pointer is over a band (which then sets the hovered row) */
	let overBand = $state(false);

	function move(event: PointerEvent) {
		// elements with their own hover (strips, the table) set the row themselves; clearing it here would flicker
		if ((event.target as Element).closest(OWN_CLICKS)) {
			overBand = false;
			return;
		}
		const hit = bandAt(event.clientX, event.clientY);
		if (hit?.kind === 'row') app.hover = hit.row;
		else if (overBand) app.hover = null;
		overBand = hit !== null;
	}

	function leave() {
		if (overBand) app.hover = null;
		overBand = false;
	}

	function click(event: MouseEvent) {
		const hit = band(event);
		if (hit?.kind === 'row') app.pick(hit.row);
		else if (hit?.kind === 'gap') app.toggleGap(hit.side);
	}
</script>

<div class="scroll">
	<!-- the row index buttons in the table pin rows by keyboard -->
	<!-- svelte-ignore a11y_click_events_have_key_events, a11y_no_static_element_interactions -->
	<div class="flow" class:stale={app.stale} style:cursor={overBand ? 'pointer' : null} onclick={click}
		onpointermove={move} onpointerleave={leave}>
		<div class="bands" style:top="{HEADER_HEIGHT}px" aria-hidden="true">
			{#each app.rowLines as line}
				<div
					class="band"
					class:row={line.kind === 'row'}
					class:test={line.kind === 'row' && line.row >= app.trainSize}
					class:collapsed={line.kind === 'gap' && !line.expanded}
					class:hovered={line.kind === 'row' && line.row === app.hover}
					class:pinned={line.kind === 'row' && app.result !== null && line.row === app.focus}
					style:height="{lineHeight(line)}px"
					data-band-row={line.kind === 'row' ? line.row : undefined}
					data-band-gap={line.kind === 'gap' ? line.side : undefined}
				></div>
			{/each}
		</div>
		<div class="input" data-tour="input">
			<div class="section-title"><h2>Input</h2></div>
			<InputTable {app} />
		</div>
		{#if app.result}
			<div class="modules">
				{#each moduleGroups(app.manifest!.structure.sections) as group (group.module)}
					{@const description = app.manifest!.structure.modules[group.module]?.description ?? ''}
					<div class="module" data-module={group.module}
						style:--module-color="var(--module-{group.module})" style:--module-bg="var(--module-{group.module}-bg)">
						<div class="module-bar" role="note" aria-label="{MODULE_TITLE[group.module]}: {description}"
							onpointermove={(e) => tooltip.show(e, [MODULE_TITLE[group.module], description])}
							onpointerleave={() => tooltip.hide()}>
							<span>{MODULE_TITLE[group.module]}</span>
						</div>
						<div class="sections">
							{#each group.sections as section (section.id)}
								<FlowSection {app} {section} />
							{/each}
						</div>
					</div>
				{/each}
			</div>
		{/if}
	</div>
</div>
{#if app.result}<StageDialog {app} /><RowDialog {app} />{/if}

<style>
	.scroll {
		overflow-x: auto;
		padding-bottom: 8px;
	}
	.flow {
		position: relative;
		display: flex;
		gap: 16px;
		width: max-content;
		min-width: 100%;
	}
	.flow > :not(.bands) {
		position: relative;
	}
	.modules {
		display: flex;
		gap: 28px;
	}
	.sections {
		display: flex;
		gap: 16px;
	}
	/* over the module's sections: its title on a pastel tab in the module's color, above a line in
	   that color, then some air */
	.module-bar {
		box-sizing: border-box;
		height: var(--module-h);
		padding-bottom: 8px;
		display: flex;
		align-items: flex-end;
		cursor: default;
	}
	.module-bar span {
		width: 100%;
		padding: 5px 8px 4px;
		border-radius: 6px 6px 0 0;
		border-bottom: 2px solid var(--module-color);
		background: var(--module-bg);
		font-size: 14px;
		font-weight: 600;
		line-height: 1;
		letter-spacing: 0.08em;
		text-transform: uppercase;
		color: var(--module-color);
		white-space: nowrap;
	}
	.flow.stale .sections {
		opacity: 0.45;
	}
	.bands {
		position: absolute;
		left: 0;
		right: 0;
		display: flex;
		flex-direction: column;
	}
	.band {
		box-sizing: border-box;
	}
	.band.row {
		border-top: 1px solid var(--bg);
		border-bottom: 1px solid var(--bg);
		background: var(--band);
	}
	/* rows hidden in a collapsed gap: hatched, so the line reads as rows, not empty space */
	.band.collapsed {
		border-top: 1px dashed var(--border);
		border-bottom: 1px dashed var(--border);
		background: repeating-linear-gradient(135deg, var(--band) 0 3px, transparent 3px 7px);
	}
	.band.row.test {
		background: var(--test-bg);
	}
	.band.row.hovered {
		background: var(--band-hover);
	}
	.band.row.pinned {
		background: var(--band-pin);
	}
	.section-title {
		/* no module bar over the data: its title lines up with the section titles */
		box-sizing: border-box;
		height: calc(var(--module-h) + var(--section-h) + var(--part-h) + var(--arc-h));
		padding-top: var(--module-h);
		display: flex;
		align-items: flex-start;
	}
	.section-title h2 {
		height: var(--section-h);
		display: flex;
		align-items: center;
		font-size: 14px;
		font-weight: 600;
		margin: 0;
		border-bottom: 2px solid var(--border);
		width: 100%;
	}
</style>
