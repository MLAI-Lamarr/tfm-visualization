<script lang="ts">
	// Every cell of a row side by side (cell kinds), or every token (token kinds: the readout tokens,
	// then the cells): one narrow row-aligned sub-column each, the vector squeezed into its width
	// (hover shows every dimension, the dialog the selected one wide). One color domain for the
	// column; the readout tokens get their own when their scale differs clearly from the cells'.
	// A click on a sub-column selects that cell or token, then opens the row dialog. Token columns
	// leave a gap on their left where the flow's row bands show (the matrices beside them cover
	// the column gaps): a click there pins the row without a dialog (components/Flow.svelte).
	import { nr } from '#lib/numbering.ts';
	import type { MatrixView } from '#lib/tensor.ts';
	import { formatValue, robustMax } from '#lib/viz/domain.ts';
	import RowStrips from '#lib/viz/RowStrips.svelte';
	import { BAND_GAP, SUB, subCount, subWidth } from './cells.ts';
	import { pickRow, rowName, stripProps, type RendererProps } from './props.ts';
	import { rowView } from './views.ts';

	let { tensor, stage, ctx }: RendererProps = $props();

	/** readout and cell domains further apart than this get a domain each */
	const SEPARATE_RATIO = 4;

	// primitives: an equal value after a context rebuild (hover) keeps the views, so nothing is redrawn
	const kind = $derived(ctx.kindOf(stage));
	const tokens = $derived(kind === 'token_vectors');
	const count = $derived(subCount(kind, tensor, ctx.readout, ctx.cellCount));
	const readout = $derived(tokens ? Math.min(ctx.readout, count) : 0);
	const views = $derived(
		Array.from({ length: count }, (_, i) => rowView(kind, tensor, { head: 0, cell: i, token: i })!)
	);
	const selected = $derived(tokens ? ctx.token : ctx.cell);

	/** several views side by side, for one domain over them */
	function joined(parts: MatrixView[]): MatrixView {
		const cols = parts[0]?.cols ?? 0;
		return {
			rows: parts[0]?.rows ?? 0,
			cols: cols * parts.length,
			get: (r, c) => parts[Math.floor(c / cols)].get(r, c % cols)
		};
	}
	const domains = $derived.by(() => {
		const all = robustMax(joined(views));
		if (readout === 0 || readout === count) return { readout: all, cells: all };
		const [r, c] = [robustMax(joined(views.slice(0, readout))), robustMax(joined(views.slice(readout)))];
		return Math.max(r, c) / Math.min(r, c) > SEPARATE_RATIO ? { readout: r, cells: c } : { readout: all, cells: all };
	});

	const name = (i: number) => (tokens ? ctx.tokenName(i) : ctx.cellName(i));
	const select = (i: number) => (tokens ? ctx.selectToken(i) : ctx.selectCell(i));
</script>

<div class="with-rail">
{#if tokens}<div class="band-gap" style:width="{BAND_GAP}px" data-testid="band-gap"></div>{/if}
<div class="cells" style:width="{subWidth(count)}px" style:gap="{SUB.gap}px" data-testid="cell-columns">
	{#each views as view, i (i)}
		<div class="sub" class:selected={i === selected} data-sub={i}>
			<RowStrips {view} kind="diverging" domain={i < readout ? domains.readout : domains.cells} width={SUB.width}
				describe={(r, c, v) => [
						rowName(r, ctx),
						`${name(i)}, dim ${nr(c)}: ${formatValue(v)}`,
						...(i === selected ? [] : [`click: select ${name(i)}`])
					]}
				label="{stage.title}: {name(i)}, {view.rows} rows × {view.cols} dimensions"
				{...stripProps(ctx, stage)}
				onpick={(row) => {
					select(i);
					pickRow(ctx, stage)(row);
				}} />
		</div>
	{/each}
</div>
</div>

<style>
	.with-rail,
	.cells {
		display: flex;
	}
	.band-gap {
		flex: none;
	}
	.sub {
		position: relative;
		cursor: pointer;
	}
	/* any other cell or token: outlined on hover, it can be selected */
	.sub:not(.selected):hover::after {
		content: '';
		position: absolute;
		inset: -1px;
		border: 1px dashed var(--accent);
		border-radius: 2px;
		pointer-events: none;
	}
	/* the selected one: a frame joined to its filled header tab (components/CellHeader.svelte) */
	.sub.selected::after {
		content: '';
		position: absolute;
		inset: 0 -1px -1px;
		border: 2px solid var(--accent);
		border-top: none;
		border-radius: 0 0 3px 3px;
		pointer-events: none;
		z-index: 1;
	}
</style>
