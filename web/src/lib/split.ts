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

/** `trainSize` rounded and clamped: every class in train, at least one test row */
export function clampTrainSize(trainSize: number, labels: readonly number[]): number {
	return Math.min(Math.max(Math.round(trainSize), minTrainSize(labels)), labels.length - 1);
}
