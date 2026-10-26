/**
 * Color-scale domain for a heatmap: the 99th percentile of |value|, so a few outlier
 * dimensions don't wash out the rest (values beyond it saturate). Display only.
 */
import type { MatrixView } from '#lib/tensor.ts';

export function robustMax(view: MatrixView, colLimit = view.cols): number {
	const values: number[] = [];
	for (let r = 0; r < view.rows; r++) {
		for (let c = 0; c < colLimit; c++) {
			const v = Math.abs(view.get(r, c));
			if (Number.isFinite(v)) values.push(v);
		}
	}
	if (!values.length) return 1;
	values.sort((a, b) => a - b);
	return values[Math.floor(0.99 * (values.length - 1))] || values[values.length - 1] || 1;
}

export const formatValue = (v: number) =>
	Number.isNaN(v) ? 'missing' : Math.abs(v) >= 100 ? v.toFixed(1) : v.toPrecision(3);
