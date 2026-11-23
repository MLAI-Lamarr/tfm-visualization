/**
 * Bounds of the train/test border. Every class of the sample keeps at least one train row:
 * the graph is told the sample's class count, and a class without train rows would still get
 * a probability (TabPFNClassifier only knows the classes it was fit on). Train rows come first,
 * so the border can't move above the first row of the class that appears last.
 */

/** The smallest train size (≥ 1) whose rows contain every class that occurs in `labels` */
export function minTrainSize(labels: readonly number[]): number {
	const missing = new Set(labels);
	for (let i = 0; i < labels.length; i++) {
		missing.delete(labels[i]);
		if (missing.size === 0) return i + 1;
	}
	return 1;
}

/** Regression: R² needs two test rows, and the target's standardization two train rows */
export const MIN_REGRESSION_SIDE = 2;

/** The smallest train size: classification keeps every class in train, regression two rows */
export const lowestTrainSize = (labels: readonly number[], regression = false): number =>
	regression ? MIN_REGRESSION_SIDE : minTrainSize(labels);

/** `trainSize` rounded and clamped: every class in train and at least one test row (classification), or
 * at least two rows on each side (regression) */
export function clampTrainSize(trainSize: number, labels: readonly number[], regression = false): number {
	const highest = labels.length - (regression ? MIN_REGRESSION_SIDE : 1);
	return Math.min(Math.max(Math.round(trainSize), lowestTrainSize(labels, regression)), highest);
}
