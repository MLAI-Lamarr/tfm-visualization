/** The shared CSV cases (tests/fixtures/csv_cases.json), also run by tests/test_csv.py. */
import { describe, expect, it } from 'vitest';
import { DatasetError, detectSeparator, readTable } from '#lib/datasets/csv.ts';
import { nanToNull, readJson } from '#lib/datasets/fixtures.ts';

interface Case {
	name: string;
	text: string;
	target?: string;
	exclude?: string[];
	task?: 'classification' | 'regression';
	expect:
		| { error: Record<string, string | number> }
		| { feature_names: string[]; class_names: string[]; features: (number | null)[][]; labels: number[]; dropped: number };
}

const { cases } = readJson<{ cases: Case[] }>('tests/fixtures/csv_cases.json');

describe('shared CSV cases', () => {
	for (const c of cases) {
		it(c.name, () => {
			const read = () => readTable(c.text, c.target, c.exclude ?? [], c.task);
			if ('error' in c.expect) {
				const { code, ...params } = c.expect.error;
				let error: unknown;
				try {
					read();
				} catch (e) {
					error = e;
				}
				expect(error).toBeInstanceOf(DatasetError);
				const e = error as DatasetError;
				expect(e.code, e.message).toBe(code);
				expect(Object.fromEntries(Object.keys(params).map((k) => [k, e.params[k]]))).toEqual(params);
				return;
			}
			const table = read();
			expect(table.featureNames).toEqual(c.expect.feature_names);
			expect(table.classNames).toEqual(c.expect.class_names);
			expect(nanToNull(table.features)).toEqual(c.expect.features);
			expect(table.labels).toEqual(c.expect.labels);
			expect(table.dropped).toBe(c.expect.dropped);
		});
	}
});

it('detects the separator', () => {
	expect(detectSeparator('a;b;c\n1,2;3')).toBe(';');
	expect(detectSeparator('"a;b",c\n')).toBe(',');
	expect(detectSeparator('a\tb\n')).toBe('\t');
	expect(detectSeparator('single\n')).toBe(',');
});
