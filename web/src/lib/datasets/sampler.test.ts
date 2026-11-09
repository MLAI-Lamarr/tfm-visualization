/**
 * The TypeScript PRNG and sampler draw exactly what Python drew: tests/fixtures/datasets_golden.json
 * (scripts/make_dataset_golden.py), csv specs over datasets/penguins.csv.
 */
import { describe, expect, it } from 'vitest';
import { readTable } from '#lib/datasets/csv.ts';
import { nanToNull, readJson, readText } from '#lib/datasets/fixtures.ts';
import { Rng } from '#lib/datasets/prng.ts';
import { drawSample } from '#lib/datasets/sampler.ts';
import { importedDataset, resolveSpec, type CsvSpec } from '#lib/datasets/spec.ts';

interface Golden {
	csv: string;
	prng: Record<string, { next: number[]; integer: number[]; below: number[]; normal: number[]; shuffle: number[] }>;
	cases: {
		name: string;
		spec: CsvSpec & { file: string };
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
		it(c.name, () => {
			const table = readTable(text, c.spec.target, c.spec.exclude ?? []);
			const resolved = resolveSpec(c.spec, table);
			expect([resolved.rows, resolved.trainSize, table.classNames]).toEqual([c.rows, c.train_size, c.class_names]);
			for (const sample of c.samples) {
				const drawn = drawSample(table, resolved, sample.seed);
				expect(nanToNull(drawn.rows)).toEqual(sample.rows);
				expect(drawn.labels).toEqual(sample.labels);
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
