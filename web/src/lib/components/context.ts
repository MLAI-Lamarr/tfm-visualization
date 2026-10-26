import type { RenderContext } from '#lib/renderers/props.ts';
import type { App } from '#lib/state/app.svelte.ts';

/** The render context for the latest result. */
export function renderContext(app: App, large: boolean, scale = 1): RenderContext {
	return {
		trainSize: app.result!.trainSize,
		classNames: app.dataset!.class_names,
		featureNames: app.dataset!.feature_names,
		head: app.head,
		focus: app.focus,
		hover: app.hover,
		lines: app.rowLines,
		pick: (row, from) => app.pick(row, from),
		pinnedFrom: app.pinnedFrom,
		setHover: (row) => (app.hover = row),
		large,
		scale
	};
}
