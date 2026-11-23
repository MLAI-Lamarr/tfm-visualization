import type { RenderContext } from '#lib/renderers/props.ts';
import type { App } from '#lib/state/app.svelte.ts';
import { nr } from '#lib/numbering.ts';
import { cellLabel, quantileDecoder, shapeKind, tokenLabel } from '#lib/structure.ts';
import type { Section } from '#lib/types.ts';

/** The render context for the latest result, in `section` (its head). In a flow column (`flow`), a click on
 * a row opens its row dialog. */
export function renderContext(app: App, large: boolean, scale = 1, section?: Section, flow = false): RenderContext {
	return {
		trainSize: app.result!.trainSize,
		classNames: app.dataset!.class_names,
		featureNames: app.dataset!.feature_names,
		head: app.headOf(section),
		cell: app.cellIndex,
		token: app.token,
		kindOf: (stage) => (section ? shapeKind(app.manifest!.structure, section, stage) : stage.kind),
		cellName: (cell) => (app.cells ? cellLabel(app.cells, cell, app.dataset!.feature_names) : `Cell ${nr(cell)}`),
		tokenName: (token) => (app.cells ? tokenLabel(app.cells, token, app.dataset!.feature_names) : `Token ${nr(token)}`),
		readout: app.cells?.readout ?? 0,
		cellCount: app.cells?.count ?? 1,
		selectCell: (cell) => app.selectCell(cell),
		selectToken: (token) => app.selectToken(token),
		focus: app.focus,
		hover: app.hover,
		lines: app.rowLines,
		pick: (row, from) => app.pick(row, from),
		pinnedFrom: app.pinnedFrom,
		setHover: (row) => (app.hover = row),
		labels: app.labels,
		target: app.targetScale,
		summary: (stage) => quantileDecoder(app.manifest!.structure, app.result!.outputs, stage.output),
		large,
		scale,
		inspect:
			section && flow
				? (row, stage) =>
						app.inspect(row, {
							kind: 'stage',
							section: section.id,
							stage: stage.id,
							layer: section.per_layer ? app.layerOf(section) : null
						})
				: undefined
	};
}
