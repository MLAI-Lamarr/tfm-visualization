/**
 * CSV dataset specs in the browser, ported from the csv part of tfm_viz/datasets/spec.py: the
 * same keys, defaults and checks. An imported dataset is its CSV text plus such a spec; its
 * samples are drawn here (the model and everything shown about it stay ONNX outputs).
 */
import { DatasetError, MAX_CLASSES, type Table, tableFromRecords, parseCsv } from '#lib/datasets/csv.ts';
import { drawSample, type SampleOptions } from '#lib/datasets/sampler.ts';
import type { Dataset } from '#lib/types.ts';

export const CSV_ROWS = 60;
export const CSV_MIN_TEST = 10;
export const DEFAULT_SAMPLES = 20;

/** The JSON spec of a csv dataset (as in datasets/*.json, without "file") */
export interface CsvSpec {
	source: 'csv';
	title: string;
	description?: string;
	target?: string;
	exclude?: string[];
	rows?: number;
	train_size?: number;
	samples?: number;
	seed?: number;
	label_noise?: number;
	balanced?: boolean;
	missing?: number;
}

export interface ResolvedSpec extends SampleOptions {
	samples: number;
	seed: number;
}

const specError = (message: string) => new DatasetError('spec', message);

function integer(spec: CsvSpec, key: 'rows' | 'train_size' | 'samples' | 'seed', fallback: number): number {
	const value = spec[key] ?? fallback;
	if (!Number.isInteger(value)) throw specError(`'${key}' must be an integer, got ${value}`);
	return value;
}

function fraction(spec: CsvSpec, key: 'label_noise' | 'missing'): number {
	const value = spec[key] ?? 0;
	if (!(value >= 0 && value < 1)) throw specError(`'${key}' must be in [0, 1), got ${value}`);
	return value;
}

/** The sizes and options a spec gives for a table, with the csv defaults; throws DatasetError */
export function resolveSpec(spec: CsvSpec, table: Table): ResolvedSpec {
	const k = table.classNames.length;
	const n = table.labels.length;
	const rows = integer(spec, 'rows', Math.min(CSV_ROWS, n));
	const defaultTrain = rows - Math.max(CSV_MIN_TEST, k);
	if (spec.train_size === undefined && defaultTrain < k) {
		throw new DatasetError(
			'too_few_rows',
			`${n} usable rows are too few for ${k} classes: need at least ${k + Math.max(CSV_MIN_TEST, k)} (or set rows and train size)`,
			{ rows: n }
		);
	}
	const trainSize = integer(spec, 'train_size', defaultTrain);
	const samples = integer(spec, 'samples', DEFAULT_SAMPLES);
	const seed = integer(spec, 'seed', 0);
	if (samples < 1) throw specError(`'samples' must be >= 1, got ${samples}`);
	if (!(seed >= 0 && seed < 2 ** 32)) throw specError(`'seed' must be in [0, 2^32), got ${seed}`);
	if (!(k >= 2 && k <= MAX_CLASSES)) throw specError(`needs 2 to ${MAX_CLASSES} classes, got ${k}`);
	const testSize = rows - trainSize;
	if (trainSize < k || testSize < k) {
		throw specError(
			`every class must appear in train and test: with ${k} classes, train size (${trainSize}) and rows − train size (${testSize}) must both be ≥ ${k}`
		);
	}
	if (rows > n) throw specError(`the source has only ${n} rows, the spec asks for ${rows}`);
	const balanced = spec.balanced ?? false;
	if (balanced && Math.floor(rows / k) < 2) {
		throw specError(`balanced: ${rows} rows give fewer than 2 per class for ${k} classes`);
	}
	return { rows, trainSize, samples, seed, balanced, labelNoise: fraction(spec, 'label_noise'), missing: fraction(spec, 'missing') };
}

export function csvTable(records: string[][], spec: CsvSpec): Table {
	return tableFromRecords(records, spec.target, spec.exclude ?? []);
}

/** An imported dataset as the app uses it: name `imported:<id>`, every sample drawn */
export function importedDataset(id: string, spec: CsvSpec, text: string): Dataset {
	const table = csvTable(parseCsv(text), spec);
	const resolved = resolveSpec(spec, table);
	const samples = [];
	for (let s = resolved.seed; s < resolved.seed + resolved.samples; s++) {
		samples.push({ seed: s, ...drawSample(table, resolved, s) });
	}
	return {
		name: importedName(id),
		title: spec.title,
		description: spec.description ?? '',
		group: 'imported',
		formula: null,
		spec: { ...spec },
		feature_names: table.featureNames,
		class_names: table.classNames,
		train_size: resolved.trainSize,
		samples
	};
}

export const IMPORTED_PREFIX = 'imported:';
export const importedName = (id: string) => IMPORTED_PREFIX + id;
export const importedId = (name: string) => (name.startsWith(IMPORTED_PREFIX) ? name.slice(IMPORTED_PREFIX.length) : null);
