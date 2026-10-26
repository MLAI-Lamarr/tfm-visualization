import type { RenderContext } from '#lib/renderers/props.ts';
import type { App } from '#lib/state/app.svelte.ts';

/** The render context for the latest result. */
export function renderContext(app: App, large: boolean): RenderContext {
	return {
		trainSize: app.result!.trainSize,
		classNames: app.dataset!.class_names,
		featureNames: app.dataset!.feature_names,
		head: app.head,
		focusTrain: app.focusTrain,
		focusTest: app.focusTest,
		pick: (row) => app.pick(row),
		large
	};
}
