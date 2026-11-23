/**
 * CSV files as dataset tables, ported from tfm_viz/datasets/csvfile.py (the rules are listed
 * there). Both readers must agree on tests/fixtures/csv_cases.json (csv.test.ts).
 */
import type { Task } from '#lib/types.ts';

export const MISSING = new Set(['', 'na', 'n/a', 'nan', 'null', '?', '-']);
const NUMBER = /^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$/;
const SEPARATORS = [',', ';', '\t'] as const;
export const MAX_CLASSES = 10;

export type DatasetErrorParams = Record<string, string | number>;

/** A dataset problem; `code` and `params` match the Python CsvError (and SpecError has code 'spec') */
export class DatasetError extends Error {
	constructor(
		readonly code: string,
		message: string,
		readonly params: DatasetErrorParams = {}
	) {
		super(message);
	}
}

export interface Table {
	/** rows x features, NaN = missing */
	features: number[][];
	/** class index per row, or the target (regression) */
	labels: number[];
	featureNames: string[];
	/** [] for regression */
	classNames: string[];
	/** rows dropped for a missing target */
	dropped: number;
}

export function detectSeparator(text: string): string {
	const counts: Record<string, number> = { ',': 0, ';': 0, '\t': 0 };
	let quoted = false;
	for (const ch of text) {
		if (ch === '"') quoted = !quoted;
		else if (!quoted && (ch === '\r' || ch === '\n')) break;
		else if (!quoted && ch in counts) counts[ch] += 1;
	}
	let best: string = SEPARATORS[0];
	for (const s of SEPARATORS) if (counts[s] > counts[best]) best = s;
	return counts[best] > 0 ? best : ',';
}

/** The records of a CSV text (header first), fields untrimmed */
export function parseCsv(text: string): string[][] {
	if (text.startsWith('﻿')) text = text.slice(1);
	const sep = detectSeparator(text);
	const records: string[][] = [];
	let record: string[] = [];
	let field = '';
	let quoted = false;
	let atStart = true;
	let quoteRecord = 0;
	const isBlank = (r: string[]) => r.length === 1 && r[0] === '';
	for (let i = 0; i < text.length; i++) {
		const ch = text[i];
		if (quoted) {
			if (ch === '"') {
				if (text[i + 1] === '"') {
					field += '"';
					i++;
				} else quoted = false;
			} else field += ch;
		} else if (ch === '"' && atStart) {
			quoted = true;
			atStart = false;
			quoteRecord = records.length + 1;
		} else if (ch === sep) {
			record.push(field);
			field = '';
			atStart = true;
		} else if (ch === '\r' || ch === '\n') {
			if (ch === '\r' && text[i + 1] === '\n') i++;
			record.push(field);
			if (!isBlank(record)) records.push(record);
			record = [];
			field = '';
			atStart = true;
		} else {
			field += ch;
			atStart = false;
		}
	}
	if (quoted) {
		throw new DatasetError('unclosed_quote', `a quoted field opened in record ${quoteRecord} is never closed`, {
			row: quoteRecord - 1
		});
	}
	record.push(field);
	if (!isBlank(record)) records.push(record);
	return records;
}

/** Python's str.strip(): whitespace at both ends */
export const strip = (s: string) => s.trim();
export const isMissing = (cell: string) => MISSING.has(cell.toLowerCase());
export const toNumber = (cell: string): number | null => (NUMBER.test(cell) ? Number(cell) : null);

/** Code point order (Python's string order; JavaScript's default sort compares UTF-16 units) */
export function compareCodePoints(a: string, b: string): number {
	const x = [...a];
	const y = [...b];
	for (let i = 0; i < Math.min(x.length, y.length); i++) {
		const d = x[i].codePointAt(0)! - y[i].codePointAt(0)!;
		if (d !== 0) return d;
	}
	return x.length - y.length;
}

/** The header of a CSV text, trimmed (for the import dialog's column choices) */
export function readHeader(records: string[][]): string[] {
	return (records[0] ?? []).map(strip);
}

export function readTable(text: string, target?: string | null, exclude: string[] = [], task: Task = 'classification'): Table {
	return tableFromRecords(parseCsv(text), target, exclude, task);
}

export function tableFromRecords(
	records: string[][],
	target?: string | null,
	exclude: string[] = [],
	task: Task = 'classification'
): Table {
	if (records.length === 0) throw new DatasetError('empty', 'the file is empty');
	const header = readHeader(records);
	header.forEach((name, c) => {
		if (!name) throw new DatasetError('empty_column_name', `column ${c + 1} has no name`, { column: c + 1 });
	});
	const seen = new Set<string>();
	for (const name of header) {
		if (seen.has(name)) throw new DatasetError('duplicate_column', `the column name '${name}' repeats`, { column: name });
		seen.add(name);
	}
	records.slice(1).forEach((record, i) => {
		if (record.length !== header.length) {
			throw new DatasetError('ragged', `row ${i + 1} has ${record.length} fields, the header ${header.length}`, {
				row: i + 1,
				expected: header.length,
				got: record.length
			});
		}
	});
	if (records.length < 2) throw new DatasetError('no_rows', 'the file has a header but no rows');
	const targetName = target ?? header[header.length - 1];
	for (const name of [targetName, ...exclude]) {
		if (!header.includes(name)) {
			throw new DatasetError('unknown_column', `no column '${name}' (columns: ${header.join(', ')})`, { column: name });
		}
	}
	if (exclude.includes(targetName)) {
		throw new DatasetError('target_excluded', `the target '${targetName}' is excluded`, { column: targetName });
	}
	const t = header.indexOf(targetName);
	const featureCols = header.flatMap((name, c) => (c !== t && !exclude.includes(name) ? [c] : []));
	if (featureCols.length === 0) throw new DatasetError('no_features', 'no feature columns left');

	const rows = records.slice(1).map((record) => record.map(strip));
	for (const c of featureCols) {
		rows.forEach((row, i) => {
			const cell = row[c];
			if (!isMissing(cell) && toNumber(cell) === null) {
				const hint = /^[+-]?\d+,\d+$/.test(cell)
					? ' (use a dot as the decimal separator)'
					: ' (exclude the column to import the rest)';
				throw new DatasetError('text_in_feature', `column '${header[c]}', row ${i + 1}: '${cell}' is not a number${hint}`, {
					column: header[c],
					row: i + 1
				});
			}
		});
	}

	const kept = rows.filter((row) => !isMissing(row[t]));
	const values = kept.map((row) => row[t]);
	const numeric = values.map(toNumber);
	const features = () => kept.map((row) => featureCols.map((c) => (isMissing(row[c]) ? NaN : Number(row[c]))));
	const featureNames = featureCols.map((c) => header[c]);
	if (task === 'regression') {
		rows.forEach((row, i) => {
			if (!isMissing(row[t]) && toNumber(row[t]) === null) {
				throw new DatasetError(
					'text_in_target',
					`the target '${targetName}', row ${i + 1}: '${row[t]}' is not a number (regression needs a numeric target)`,
					{ column: targetName, row: i + 1 }
				);
			}
		});
		const distinct = new Set(numeric).size;
		if (distinct < 2) {
			throw new DatasetError('constant_target', `the target '${targetName}' needs at least 2 distinct values, has ${distinct}`, {
				count: distinct
			});
		}
		return { features: features(), labels: numeric as number[], featureNames, classNames: [], dropped: rows.length - kept.length };
	}
	let classNames: string[];
	let labels: number[];
	if (numeric.every((v) => v !== null)) {
		const names = new Map<number, string>();
		numeric.forEach((v, i) => {
			if (!names.has(v!)) names.set(v!, values[i]);
		});
		const order = [...names.keys()].sort((a, b) => a - b);
		classNames = order.map((v) => names.get(v)!);
		labels = numeric.map((v) => order.indexOf(v!));
	} else {
		classNames = [...new Set(values)].sort(compareCodePoints);
		labels = values.map((v) => classNames.indexOf(v));
	}
	if (classNames.length > MAX_CLASSES) {
		throw new DatasetError(
			'too_many_classes',
			`the target '${targetName}' has ${classNames.length} distinct values, at most ${MAX_CLASSES} classes are possible (a numeric target with many values is regression)`,
			{ count: classNames.length }
		);
	}
	if (classNames.length < 2) {
		throw new DatasetError('too_few_classes', `the target '${targetName}' needs at least 2 classes, has ${classNames.length}`, {
			count: classNames.length
		});
	}
	return { features: features(), labels, featureNames, classNames, dropped: rows.length - kept.length };
}
