import { describe, expect, it } from 'vitest';
import { LAYOUT, rowLineCenter } from '#lib/layout.ts';
import type { RowLine } from '#lib/state/app.svelte.ts';

describe('rowLineCenter', () => {
	// rows 0-2 hidden in the train gap, 3-4 listed, the border, 5 listed, 6-9 hidden in the test gap
	const lines: RowLine[] = [
		{ kind: 'gap', side: 'train', count: 3, expanded: false },
		{ kind: 'row', row: 3 },
		{ kind: 'row', row: 4 },
		{ kind: 'border' },
		{ kind: 'row', row: 5 },
		{ kind: 'gap', side: 'test', count: 4, expanded: false }
	];
	const R = LAYOUT.row;

	it('finds a listed row', () => {
		expect(rowLineCenter(lines, 3)).toBe(R + R / 2);
		expect(rowLineCenter(lines, 5)).toBe(3 * R + LAYOUT.split + R / 2);
	});

	it('finds the collapsed gap that hides a row', () => {
		expect(rowLineCenter(lines, 1)).toBe(R / 2);
		expect(rowLineCenter(lines, 8)).toBe(4 * R + LAYOUT.split + R / 2);
	});

	it('an expanded gap hides nothing', () => {
		expect(rowLineCenter([{ kind: 'gap', side: 'train', count: 3, expanded: true }], 1)).toBeNull();
	});
});
