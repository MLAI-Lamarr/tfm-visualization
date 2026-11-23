/**
 * Draws a dataset's samples, ported from tfm_viz/datasets/sampler.py (the order of random draws
 * is fixed there): a stream of points per source (a table's rows, or synthetic features and
 * label), then balancing, label noise, the split and missing cells; regression: the first points,
 * the split by one shuffle and missing cells. sampler.test.ts compares with
 * tests/fixtures/datasets_golden.json.
 */
import { DatasetError, type Table } from '#lib/datasets/csv.ts';
import type { Expression } from '#lib/datasets/expr.ts';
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

/** features and the class index, or the target (regression) */
export type Point = [number[], number];

/** Where points come from: class names ([] for regression) and a stream of points drawn with an rng */
export interface Source {
	classNames: string[];
	regression: boolean;
	points(rng: Rng): Generator<Point>;
}

export function tableSource(table: Table, regression = false): Source {
	return {
		classNames: table.classNames,
		regression,
		*points(rng) {
			const order = table.labels.map((_, i) => i);
			for (let i = 0; i < order.length; i++) {
				const j = i + rng.below(order.length - i);
				[order[i], order[j]] = [order[j], order[i]];
				yield [table.features[order[i]], table.labels[order[i]]];
			}
		}
	};
}

const show = (env: Record<string, number>) =>
	`{${Object.entries(env)
		.map(([k, v]) => `${k}: ${v}`)
		.join(', ')}}`;

/** Per point every feature expression in order, then the label: its value is the class index (or the
 * target: regression) */
export function syntheticSource(features: [string, Expression][], label: Expression, classNames: string[], regression = false): Source {
	const k = classNames.length;
	return {
		classNames,
		regression,
		*points(rng) {
			for (;;) {
				const env: Record<string, number> = {};
				for (const [name, expression] of features) {
					const value = expression.evaluate(env, rng);
					if (!Number.isFinite(value)) {
						throw new DatasetError('spec', `feature ${name} = ${expression.source} gave ${value} (at ${show(env)})`);
					}
					env[name] = value;
				}
				const y = label.evaluate(env, rng);
				if (regression) {
					if (!Number.isFinite(y)) {
						throw new DatasetError('spec', `label ${label.source} gave ${y} at ${show(env)}; the target must be a finite number`);
					}
					yield [Object.values(env), y];
					continue;
				}
				if (!(Number.isInteger(y) && y >= 0 && y < k)) {
					throw new DatasetError(
						'spec',
						`label ${label.source} gave ${y} at ${show(env)}; it must be a class index 0..${k - 1} (classes: ${classNames.join(', ')})`
					);
				}
				yield [Object.values(env), y];
			}
		}
	};
}

function pool(source: Source, options: SampleOptions, rng: Rng): Point[] {
	const k = source.classNames.length;
	const stream = source.points(rng);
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
	const quota = source.classNames.map((_, c) => Math.floor(options.rows / k) + (c < options.rows % k ? 1 : 0));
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
		.flatMap((q, c) => (counts[c] < q ? [`'${source.classNames[c]}' (${counts[c]} of ${q})`] : []))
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

/** Train and test row indices of a regression sample: the shuffled order's first rows − trainSize are test */
export function regressionSplit(rows: number, trainSize: number, rng: Rng): [number[], number[]] {
	const order = rng.shuffle([...Array(rows).keys()]);
	const testSize = rows - trainSize;
	return [order.slice(testSize), order.slice(0, testSize)];
}

function withMissing(rows: number[][], options: SampleOptions, rng: Rng): number[][] {
	if (options.missing > 0) {
		for (const row of rows) {
			for (let c = 0; c < row.length; c++) {
				if (rng.next() < options.missing) row[c] = NaN;
			}
		}
	}
	return rows;
}

/** One sample: rows (train first, NaN = missing) and class indices (or targets: regression) */
export function drawSample(source: Source, options: SampleOptions, seed: number): { rows: number[][]; labels: number[] } {
	const k = source.classNames.length;
	const rng = new Rng(seed);
	if (source.regression) {
		const points = pool(source, options, rng);
		const order = regressionSplit(points.length, options.trainSize, rng).flat();
		return { rows: withMissing(order.map((i) => [...points[i][0]]), options, rng), labels: order.map((i) => points[i][1]) };
	}
	let points: Point[] = [];
	let labels: number[] = [];
	let counts: number[] = [];
	for (let attempt = 0; ; attempt++) {
		if (attempt === MAX_ATTEMPTS) {
			const rare = source.classNames.filter((_, c) => counts[c] < 2).map((n) => `'${n}'`).join(', ');
			throw new DatasetError(
				'spec',
				`class ${rare} has fewer than 2 rows in ${MAX_ATTEMPTS} attempts; make it more likely, set balanced or use more rows`
			);
		}
		points = pool(source, options, rng);
		labels = points.map(([, label]) => label);
		if (options.labelNoise > 0) {
			for (let i = 0; i < labels.length; i++) {
				if (rng.next() < options.labelNoise) labels[i] = (labels[i] + 1 + rng.below(k - 1)) % k;
			}
		}
		counts = source.classNames.map((_, c) => labels.filter((l) => l === c).length);
		if (Math.min(...counts) >= 2) break;
	}
	const [train, test] = split(labels, options.trainSize, rng);
	const order = [...train, ...test];
	return { rows: withMissing(order.map((i) => [...points[i][0]]), options, rng), labels: order.map((i) => labels[i]) };
}
