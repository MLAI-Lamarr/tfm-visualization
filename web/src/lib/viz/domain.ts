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

/**
 * Colors per row: each row's values over its first `colLimit` columns mapped to 0 … 1 (its own min to
 * max), for matrices whose rows only matter relative to themselves, like attention scores before the
 * softmax (it ignores a row's common offset). Display only; read the raw values from the original view.
 */
export function rowScaled(view: MatrixView, colLimit = view.cols): MatrixView {
	const ranges = Array.from({ length: view.rows }, (_, r) => {
		let min = Infinity;
		let max = -Infinity;
		for (let c = 0; c < colLimit; c++) {
			const v = view.get(r, c);
			if (Number.isFinite(v)) [min, max] = [Math.min(min, v), Math.max(max, v)];
		}
		return { min, span: max - min || 1 };
	});
	return {
		rows: view.rows,
		cols: view.cols,
		get: (r, c) => Math.min(1, Math.max(0, (view.get(r, c) - ranges[r].min) / ranges[r].span))
	};
}
