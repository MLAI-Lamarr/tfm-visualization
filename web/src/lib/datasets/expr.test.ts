/** The shared expression cases (tests/fixtures/expr_cases.json), also run by tests/test_datasets.py. */
import { describe, expect, it } from 'vitest';
import { Expression, ExprError } from '#lib/datasets/expr.ts';
import { readJson } from '#lib/datasets/fixtures.ts';
import { Rng } from '#lib/datasets/prng.ts';

interface Case {
	source: string;
	variables?: Record<string, number>;
	value?: number | 'NaN' | 'Infinity' | '-Infinity';
	draws?: number;
	error?: { code: string; position: number | null };
}

const { cases } = readJson<{ cases: Case[] }>('tests/fixtures/expr_cases.json');

describe('shared expression cases', () => {
	for (const c of cases) {
		it(c.source || '(empty)', () => {
			const variables = c.variables ?? {};
			const rng = new Rng(0);
			const run = () => new Expression(c.source, Object.keys(variables)).evaluate(variables, rng);
			if (c.error) {
				let error: unknown;
				try {
					run();
				} catch (e) {
					error = e;
				}
				expect(error).toBeInstanceOf(ExprError);
				const e = error as ExprError;
				expect([e.code, e.position], e.message).toEqual([c.error.code, c.error.position]);
				return;
			}
			const value = run();
			const expected = Number(c.value);
			if (Number.isNaN(expected)) expect(value).toBeNaN();
			else if (!Number.isFinite(expected)) expect(value).toBe(expected);
			else expect(Math.abs(value - expected)).toBeLessThanOrEqual(1e-12 * Math.max(1, Math.abs(expected)));
			const fresh = new Rng(0);
			for (let i = 0; i < (c.draws ?? 0); i++) fresh.next();
			expect(rng.next(), 'draws').toBe(fresh.next());
		});
	}
});

it('marks truth-valued expressions', () => {
	expect(new Expression('1 < 2').boolean).toBe(true);
	expect(new Expression('(1 < 2) xor true').boolean).toBe(true);
	expect(new Expression('not 1').boolean).toBe(true);
	expect(new Expression('(1 < 2)').boolean).toBe(true);
	expect(new Expression('1 + 2').boolean).toBe(false);
	expect(new Expression('bin(1, 0)').boolean).toBe(false);
});
