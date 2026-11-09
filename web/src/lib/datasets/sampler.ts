/**
 * Draws a dataset's samples from a table, ported from tfm_viz/datasets/sampler.py (the order of
 * random draws is fixed there). Only table sources (CSV) so far: synthetic specs come with the
 * formula creator. sampler.test.ts compares with tests/fixtures/datasets_golden.json.
 */
import { DatasetError, type Table } from '#lib/datasets/csv.ts';
import { Rng } from '#lib/datasets/prng.ts';

const MAX_ATTEMPTS = 100;
/** balancing gives up after rows * DRAWS_PER_ROW points */
const DRAWS_PER_ROW = 1000;

export interface SampleOptions {
	rows: number;
	trainSize: number;
	labelNoise: number;
	balanced: boolean;
	missing: number;
}

type Point = [number[], number];

function* tablePoints(table: Table, rng: Rng): Generator<Point> {
	const order = table.labels.map((_, i) => i);
	for (let i = 0; i < order.length; i++) {
		const j = i + rng.below(order.length - i);
		[order[i], order[j]] = [order[j], order[i]];
		yield [table.features[order[i]], table.labels[order[i]]];
	}
}

function pool(table: Table, options: SampleOptions, rng: Rng): Point[] {
	const k = table.classNames.length;
	const stream = tablePoints(table, rng);
	const points: Point[] = [];
	if (!options.balanced) {
		// pull exactly `rows` points: one more would consume a random draw
		while (points.length < options.rows) {
			const next = stream.next();
			if (next.done) break;
			points.push(next.value);
		}
		if (points.length < options.rows) {
			throw new DatasetError('spec', `the source has only ${points.length} rows, the spec asks for ${options.rows}`);
		}
		return points;
	}
	const quota = table.classNames.map((_, c) => Math.floor(options.rows / k) + (c < options.rows % k ? 1 : 0));
	const counts = quota.map(() => 0);
	const limit = options.rows * DRAWS_PER_ROW;
	let drawn = 0;
	for (const point of stream) {
		if (drawn >= limit) break; // as in Python: the point is drawn, then dropped
		drawn++;
		if (counts[point[1]] < quota[point[1]]) {
			counts[point[1]]++;
			points.push(point);
			if (points.length === options.rows) return points;
		}
	}
	const rare = quota
		.flatMap((q, c) => (counts[c] < q ? [`'${table.classNames[c]}' (${counts[c]} of ${q})`] : []))
		.join(', ');
	throw new DatasetError('spec', `can't balance the classes: too rare after ${drawn} draws: ${rare}`);
}

/** Train and test row indices, every class on both sides */
export function split(labels: number[], trainSize: number, rng: Rng): [number[], number[]] {
	const order = rng.shuffle(labels.map((_, i) => i));
	const test = new Set<number>();
	const train = new Set<number>();
	for (const side of [test, train]) {
		const seen = new Set<number>();
		for (const i of order) {
			if (!test.has(i) && !train.has(i) && !seen.has(labels[i])) {
				seen.add(labels[i]);
				side.add(i);
			}
		}
	}
	const testSize = labels.length - trainSize;
	for (const i of order) {
		if (!test.has(i) && !train.has(i)) (test.size < testSize ? test : train).add(i);
	}
	return [order.filter((i) => train.has(i)), order.filter((i) => test.has(i))];
}

/** One sample: rows (train first, NaN = missing) and class indices */
export function drawSample(table: Table, options: SampleOptions, seed: number): { rows: number[][]; labels: number[] } {
	const k = table.classNames.length;
	const rng = new Rng(seed);
	let points: Point[] = [];
	let labels: number[] = [];
	let counts: number[] = [];
	for (let attempt = 0; ; attempt++) {
		if (attempt === MAX_ATTEMPTS) {
			const rare = table.classNames.filter((_, c) => counts[c] < 2).map((n) => `'${n}'`).join(', ');
			throw new DatasetError(
				'spec',
				`class ${rare} has fewer than 2 rows in ${MAX_ATTEMPTS} attempts; make it more likely, set balanced or use more rows`
			);
		}
		points = pool(table, options, rng);
		labels = points.map(([, label]) => label);
		if (options.labelNoise > 0) {
			for (let i = 0; i < labels.length; i++) {
				if (rng.next() < options.labelNoise) labels[i] = (labels[i] + 1 + rng.below(k - 1)) % k;
			}
		}
		counts = table.classNames.map((_, c) => labels.filter((l) => l === c).length);
		if (Math.min(...counts) >= 2) break;
	}
	const [train, test] = split(labels, options.trainSize, rng);
	const order = [...train, ...test];
	const rows = order.map((i) => [...points[i][0]]);
	if (options.missing > 0) {
		for (const row of rows) {
			for (let c = 0; c < row.length; c++) {
				if (rng.next() < options.missing) row[c] = NaN;
			}
		}
	}
	return { rows, labels: order.map((i) => labels[i]) };
}
