/**
 * The TypeScript PRNG and sampler draw what Python drew: tests/fixtures/datasets_golden.json
 * (scripts/make_dataset_golden.py). csv specs over datasets/penguins.csv match exactly; synthetic
 * specs match their labels exactly and their values within 1e-12 (transcendental functions may
 * differ in the last bit between Python and JavaScript).
 */
import { describe, expect, it } from 'vitest';
import { readTable } from '#lib/datasets/csv.ts';
import { nanToNull, readJson, readText } from '#lib/datasets/fixtures.ts';
import { Rng } from '#lib/datasets/prng.ts';
import { drawSample, tableSource } from '#lib/datasets/sampler.ts';
import {
	createdDataset,
	importedDataset,
	MAX_ROWS,
	parseSynthetic,
	resolveSpec,
	resolveSynthetic,
	syntheticSpecSource,
	type CsvSpec,
	type SyntheticSpec
} from '#lib/datasets/spec.ts';

interface Golden {
	csv: string;
	prng: Record<string, { next: number[]; integer: number[]; below: number[]; normal: number[]; shuffle: number[] }>;
	cases: {
		name: string;
		spec: (CsvSpec & { file: string }) | SyntheticSpec;
		task: 'classification' | 'regression';
		rows: number;
		train_size: number;
		class_names: string[];
		samples: { seed: number; rows: (number | null)[][]; labels: number[] }[];
	}[];
}

const golden = readJson<Golden>('tests/fixtures/datasets_golden.json');
const text = readText(golden.csv);

describe('prng', () => {
	for (const [seed, draws] of Object.entries(golden.prng)) {
		it(`seed ${seed}`, () => {
			const rng = new Rng(Number(seed));
			expect(draws.next.map(() => rng.next())).toEqual(draws.next);
			expect(draws.integer.map(() => rng.integer(-3, 3))).toEqual(draws.integer);
			expect(draws.below.map(() => rng.below(7))).toEqual(draws.below);
			draws.normal.forEach((z) => expect(rng.normal(1, 2)).toBeCloseTo(z, 12));
			expect(rng.shuffle([...Array(10).keys()])).toEqual(draws.shuffle);
		});
	}
});

describe('golden samples', () => {
	for (const c of golden.cases) {
		it(`${c.spec.source}: ${c.name}`, () => {
			const spec = c.spec;
			const [source, resolved] =
				spec.source === 'csv'
					? (() => {
							const table = readTable(text, spec.target, spec.exclude ?? [], c.task);
							return [tableSource(table, c.task === 'regression'), resolveSpec(spec, table)] as const;
						})()
					: [syntheticSpecSource(parseSynthetic(spec)), resolveSynthetic(spec)];
			expect([resolved.rows, resolved.trainSize, source.classNames]).toEqual([c.rows, c.train_size, c.class_names]);
			for (const sample of c.samples) {
				const drawn = drawSample(source, resolved, sample.seed);
				if (c.task === 'regression' && spec.source === 'synthetic') {
					// a synthetic target is a computed value like the features: within 1e-12
					drawn.labels.forEach((v, r) => expect(Math.abs(v - sample.labels[r])).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(v))));
				} else expect(drawn.labels).toEqual(sample.labels);
				const rows = nanToNull(drawn.rows);
				if (spec.source === 'csv') {
					expect(rows).toEqual(sample.rows);
					continue;
				}
				rows.forEach((row, r) =>
					row.forEach((v, j) => {
						const want = sample.rows[r][j];
						if (want === null || v === null) expect(v).toBe(want);
						else expect(Math.abs(v - want)).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(want)));
					})
				);
			}
		});
	}
});

it('builds an imported dataset', () => {
	const dataset = importedDataset('abc', { source: 'csv', title: 'P', target: 'species', exclude: ['island', 'sex', 'year'] }, text);
	expect(dataset.name).toBe('imported:abc');
	expect(dataset.group).toBe('imported');
	expect(dataset.samples).toHaveLength(20);
	expect(dataset.train_size).toBe(50);
	expect(nanToNull(dataset.samples[0].rows)).toEqual(golden.cases[0].samples[0].rows);
});

it('limits a sample to MAX_ROWS rows', () => {
	const spec = golden.cases.find((c) => c.name === 'xor')!.spec as SyntheticSpec;
	const dataset = createdDataset('abc', { ...spec, rows: MAX_ROWS, train_size: MAX_ROWS - 10, samples: 1 });
	expect(dataset.samples[0].rows).toHaveLength(MAX_ROWS);
	expect(() => createdDataset('abc', { ...spec, rows: MAX_ROWS + 1, train_size: MAX_ROWS - 10 })).toThrow(
		`'rows' must be in [2, ${MAX_ROWS}], got ${MAX_ROWS + 1}`
	);
});

it('builds a created dataset', () => {
	const spec = golden.cases.find((c) => c.name === 'xor')!.spec as SyntheticSpec;
	const dataset = createdDataset('abc', spec);
	expect(dataset.name).toBe('created:abc');
	expect(dataset.group).toBe('created');
	expect(dataset.formula).toBe('y = (x1 > 0) xor (x2 > 0)');
	expect(dataset.feature_names).toEqual(['x1', 'x2']);
	expect(dataset.samples).toHaveLength(20);
});

describe('regression', () => {
	const sine = golden.cases.find((c) => c.name === 'sine')!.spec as SyntheticSpec;

	it('builds a created regression dataset', () => {
		const dataset = createdDataset('r', sine);
		expect(dataset.task).toBe('regression');
		expect(dataset.class_names).toEqual([]);
		expect(dataset.formula).toBe('y = sin(2 * x) + normal(0, 0.1)');
		expect(new Set(dataset.samples[0].labels).size).toBe(60);
	});

	it.each([
		[{ classes: ['a', 'b'] }, "a regression spec has no 'classes' (classification only)"],
		[{ label_noise: 0.1, balanced: true }, "a regression spec has no 'balanced', 'label_noise' (classification only)"],
		[{ rows: 10, train_size: 9 }, 'regression needs at least 2 train and 2 test rows'],
		[{ task: 'ranking' }, "'task' must be one of classification, regression"]
	])('rejects %j', (overrides, message) => {
		expect(() => createdDataset('r', { ...sine, ...overrides } as SyntheticSpec)).toThrow(message);
	});

	it('requires a finite target', () => {
		expect(() => createdDataset('r', { ...sine, label: 'log(x)' })).toThrow('the target must be a finite number');
	});

	it('imports a csv with a numeric target, defaults rows − 10', () => {
		const dataset = importedDataset(
			'p',
			{ source: 'csv', title: 'P', task: 'regression', target: 'body_mass_g', exclude: ['species', 'island', 'sex'] },
			text
		);
		expect([dataset.task, dataset.train_size, dataset.samples[0].rows.length, dataset.class_names]).toEqual(['regression', 50, 60, []]);
		const tiny = 'x,y\n' + [...Array(11).keys()].map((i) => `${i},${i / 2}`).join('\n');
		expect(() => importedDataset('t', { source: 'csv', title: 'T', task: 'regression' }, tiny)).toThrow('need at least 12');
	});
});
