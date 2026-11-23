/**
 * The plot's decision regions: the input grid the model is run on. Building input data only (like
 * the dataset samplers): a grid over two features, the other features held at one value each (the
 * pinned row's, else the train median). Every prediction comes from the graph; test rows only
 * attend to train rows and preprocessing uses train statistics only, so grid points can run in
 * chunks next to the train rows (tests/test_*: test_graph_test_rows_in_chunks).
 */

/** grid points per axis */
export const REGION_RES = 48;
/** grid points per run, next to the train rows (4 grid lines) */
export const REGION_CHUNK = 192;
/** padding on each side of the rows' range, as a fraction of it */
export const REGION_PAD = 0.1;

/** [min, max] of the finite values, widened when they are all equal, padded by `pad` × the range */
export function extent(values: number[], pad: number): [number, number] {
	const finite = values.filter(Number.isFinite);
	if (finite.length === 0) return [0, 1];
	let lo = Math.min(...finite);
	let hi = Math.max(...finite);
	if (lo === hi) [lo, hi] = [lo - 1, hi + 1];
	const p = (hi - lo) * pad;
	return [lo - p, hi + p];
}

/** the median of the finite values, NaN if there are none */
export function median(values: number[]): number {
	const sorted = values.filter(Number.isFinite).sort((a, b) => a - b);
	if (sorted.length === 0) return NaN;
	const mid = sorted.length >> 1;
	return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

/** Where a feature off the axes is held: the pinned row's value, or the train median when there is
 * no pinned row or its value is missing */
export interface SliceValue {
	value: number;
	from: 'row' | 'median';
}

export function sliceValues(rows: number[][], trainSize: number, pinned: number | null): SliceValue[] {
	const features = rows[0]?.length ?? 0;
	const row = pinned !== null && pinned < rows.length ? rows[pinned] : null;
	return Array.from({ length: features }, (_, f) => {
		const own = row?.[f];
		if (own !== undefined && Number.isFinite(own)) return { value: own, from: 'row' };
		return { value: median(rows.slice(0, trainSize).map((r) => r[f])), from: 'median' };
	});
}

/** a grid point's center along an axis */
export const gridCenter = (domain: [number, number], i: number, res = REGION_RES) =>
	domain[0] + ((i + 0.5) * (domain[1] - domain[0])) / res;

/** The grid as input rows: point i = gy · res + gx (gy = 0 at the bottom), feature x and y from
 * the grid, the others from the slice */
export function gridRows(
	slice: number[],
	x: number,
	y: number,
	xDomain: [number, number],
	yDomain: [number, number],
	res = REGION_RES
): number[][] {
	const rows: number[][] = [];
	for (let gy = 0; gy < res; gy++) {
		for (let gx = 0; gx < res; gx++) {
			const row = [...slice];
			row[x] = gridCenter(xDomain, gx, res);
			row[y] = gridCenter(yDomain, gy, res);
			rows.push(row);
		}
	}
	return rows;
}

/** points along the x axis of the one-feature regression plot (one background run) */
export const LINE_RES = REGION_CHUNK;

/** Points along one feature as input rows (the others from the slice): the regression curve */
export function lineRows(slice: number[], x: number, xDomain: [number, number], res = LINE_RES): number[][] {
	return Array.from({ length: res }, (_, i) => {
		const row = [...slice];
		row[x] = gridCenter(xDomain, i, res);
		return row;
	});
}
