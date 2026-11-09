import type { RenderContext } from '#lib/renderers/props.ts';
import type { App } from '#lib/state/app.svelte.ts';
import type { Section } from '#lib/types.ts';

/** The render context for the latest result, in `section` (its head). In a flow column (`flow`), a click on
 * a row opens its row dialog. */
export function renderContext(app: App, large: boolean, scale = 1, section?: Section, flow = false): RenderContext {
	return {
		trainSize: app.result!.trainSize,
		classNames: app.dataset!.class_names,
		featureNames: app.dataset!.feature_names,
		head: app.headOf(section),
		focus: app.focus,
		hover: app.hover,
		lines: app.rowLines,
		pick: (row, from) => app.pick(row, from),
		pinnedFrom: app.pinnedFrom,
		setHover: (row) => (app.hover = row),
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
