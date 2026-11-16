import { describe, expect, it } from 'vitest';
import { extent, gridCenter, gridRows, median, sliceValues } from './regions.ts';

describe('regions grid', () => {
	it('pads the finite range and widens a single value', () => {
		expect(extent([0, NaN, 10], 0.1)).toEqual([-1, 11]);
		expect(extent([2, 2], 0)).toEqual([1, 3]);
		expect(extent([NaN], 0.1)).toEqual([0, 1]);
	});

	it('takes the median of finite values', () => {
		expect(median([3, 1, NaN, 2])).toBe(2);
		expect(median([4, 1, 3, 2])).toBe(2.5);
		expect(median([NaN])).toBeNaN();
	});

	it("holds features at the pinned row's values, else the train median", () => {
		const rows = [
			[1, 10, 100],
			[3, 30, 300],
			[2, 20, NaN], // train
			[9, 90, NaN] // test, pinned below
		];
		expect(sliceValues(rows, 3, null).map((s) => s.value)).toEqual([2, 20, 200]);
		expect(sliceValues(rows, 3, 3)).toEqual([
			{ value: 9, from: 'row' },
			{ value: 90, from: 'row' },
			{ value: 200, from: 'median' }
		]);
	});

	it('lays the grid out row by row from the bottom, the axes over the slice', () => {
		const rows = gridRows([7, 8, 9], 2, 0, [0, 4], [0, 2], 2);
		expect(rows).toEqual([
			[0.5, 8, 1],
			[0.5, 8, 3],
			[1.5, 8, 1],
			[1.5, 8, 3]
		]);
		expect(gridCenter([0, 4], 1, 2)).toBe(3);
	});
});
