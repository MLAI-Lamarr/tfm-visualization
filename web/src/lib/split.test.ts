import { describe, expect, it } from 'vitest';
import { clampTrainSize, minTrainSize } from './split.ts';

describe('minTrainSize', () => {
	it('is the row after the first row of the class that appears last', () => {
		expect(minTrainSize([0, 0, 1, 0, 2, 1, 2])).toBe(5);
		expect(minTrainSize([2, 1, 0, 0])).toBe(3);
	});

	it('is at least 1', () => {
		expect(minTrainSize([1, 1, 1])).toBe(1);
		expect(minTrainSize([])).toBe(1);
	});
});

describe('clampTrainSize', () => {
	const labels = [0, 0, 1, 0, 2, 1, 2, 0];

	it('keeps every class in train', () => {
		expect(clampTrainSize(1, labels)).toBe(5);
		expect(clampTrainSize(4.4, labels)).toBe(5);
	});

	it('keeps one test row', () => {
		expect(clampTrainSize(20, labels)).toBe(7);
	});

	it('rounds a dragged position', () => {
		expect(clampTrainSize(5.6, labels)).toBe(6);
	});
});
