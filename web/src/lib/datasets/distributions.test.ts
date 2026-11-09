import { describe, expect, test } from 'vitest';
import { distributionError, distributionValue, readDistribution } from '#lib/datasets/distributions.ts';
import { Expression } from '#lib/datasets/expr.ts';

describe('distributions', () => {
	test('a distribution is read back from its expression', () => {
		for (const d of [
			{ kind: 'uniform', a: -1, b: 1 },
			{ kind: 'integer', a: 1, b: 3 },
			{ kind: 'normal', a: 0.5, b: 1e-7 }
		] as const) {
			const value = distributionValue(d);
			expect(readDistribution(value)).toEqual(d);
			expect(() => new Expression(value, [])).not.toThrow();
		}
		expect(readDistribution(' uniform( -2 ,.5 ) ')).toEqual({ kind: 'uniform', a: -2, b: 0.5 });
	});

	test('anything else is a formula', () => {
		for (const value of ['uniform(-1, 1) + 1', 'x1 * 2', 'normal(0, x1)', 'uniform(-pi, pi)', 'integer(1)']) {
			expect(readDistribution(value)).toBeNull();
		}
	});

	test('parameter errors', () => {
		expect(distributionError('uniform', -1, 1)).toBe('');
		expect(distributionError('uniform', 1, -1)).toMatch('from must be ≤ to');
		expect(distributionError('integer', 0.5, 2)).toMatch('whole numbers');
		expect(distributionError('normal', 0, -1)).toMatch('sd must be ≥ 0');
		expect(distributionError('normal', null, 1)).toMatch('enter a number for mean and sd');
	});
});
