/**
 * The flow's row bands (components/Flow.svelte) lie behind the columns; these find the band at a
 * point, so a click anywhere on a row's band (between columns, or on a column that is not per row)
 * can act on that row.
 */
export type BandHit = { kind: 'row'; row: number } | { kind: 'gap'; side: 'train' | 'test' };

export function bandAt(x: number, y: number): BandHit | null {
	for (const el of document.elementsFromPoint(x, y)) {
		if (!(el instanceof HTMLElement)) continue;
		const { bandRow, bandGap } = el.dataset;
		if (bandRow !== undefined) return { kind: 'row', row: Number(bandRow) };
		if (bandGap === 'train' || bandGap === 'test') return { kind: 'gap', side: bandGap };
	}
	return null;
}

/** The row whose band is at the point, if any */
export function bandRowAt(x: number, y: number): number | null {
	const hit = bandAt(x, y);
	return hit?.kind === 'row' ? hit.row : null;
}
