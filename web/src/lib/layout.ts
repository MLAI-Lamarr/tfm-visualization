/**
 * Fixed heights (px) of the flow. The input table and every stage column stack the same lines
 * (rows, collapsed gaps, the train/test border) under headers of the same height, so a row sits
 * at the same height everywhere. Set as CSS variables on the page by `layoutStyle`.
 */
import type { RowLine } from '#lib/state/app.svelte.ts';

export const LAYOUT = {
	row: 32, // a row (tall enough for three sub-strips), or a collapsed gap line
	split: 16, // the train/test border
	module: 34, // module bars (Input Module, ...): title on a tab above a line, then a gap to the section titles
	section: 26, // section titles (Preprocessing, ICL layer 3, ...)
	part: 22, // part titles (Attention, MLP) and head pager
	arc: 22, // residual arcs
	head: 30 // column titles and the table header
};

export const layoutStyle = Object.entries(LAYOUT)
	.map(([key, px]) => `--${key}-h: ${px}px`)
	.join('; ');

/** Height of the headers above the first line */
export const HEADER_HEIGHT = LAYOUT.module + LAYOUT.section + LAYOUT.part + LAYOUT.arc + LAYOUT.head;

export const lineHeight = (line: RowLine) => (line.kind === 'border' ? LAYOUT.split : LAYOUT.row);

/** Lines grouped for drawing: runs of consecutive rows, and spacers for everything else (`hidden`:
 * the number of rows a collapsed gap stands for) */
export type Block = { kind: 'space'; height: number; hidden?: number } | { kind: 'rows'; from: number; to: number };

export function blocks(lines: RowLine[]): Block[] {
	const out: Block[] = [];
	for (const line of lines) {
		const last = out.at(-1);
		if (line.kind !== 'row') {
			const hidden = line.kind === 'gap' && !line.expanded ? line.count : undefined;
			out.push({ kind: 'space', height: lineHeight(line), hidden });
		}
		else if (last?.kind === 'rows' && last.to === line.row) last.to += 1;
		else out.push({ kind: 'rows', from: line.row, to: line.row + 1 });
	}
	return out;
}

/** Vertical center of every listed row, from the top of the first line */
export function rowCenters(lines: RowLine[]): Map<number, number> {
	const centers = new Map<number, number>();
	let y = 0;
	for (const line of lines) {
		if (line.kind === 'row') centers.set(line.row, y + LAYOUT.row / 2);
		y += lineHeight(line);
	}
	return centers;
}

export const linesHeight = (lines: RowLine[]) => lines.reduce((sum, line) => sum + lineHeight(line), 0);

/** Vertical center of the line that shows `row`: its own line, or the collapsed gap that hides it
 * (the train gap holds the first rows, the test gap the last ones); null if neither */
export function rowLineCenter(lines: RowLine[], row: number): number | null {
	let y = 0;
	let lastListed = -1;
	for (const line of lines) {
		const h = lineHeight(line);
		if (line.kind === 'row') {
			if (line.row === row) return y + h / 2;
			lastListed = line.row;
		} else if (line.kind === 'gap' && !line.expanded) {
			if (line.side === 'train' && row < line.count) return y + h / 2;
			if (line.side === 'test' && row > lastListed) return y + h / 2;
		}
		y += h;
	}
	return null;
}
