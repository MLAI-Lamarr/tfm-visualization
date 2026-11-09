/**
 * Dataset specs in the browser, ported from tfm_viz/datasets/spec.py: the same keys, defaults and
 * checks for csv specs (imported CSV files) and synthetic specs (the formula creator). Datasets
 * stored in the browser are drawn here (the model and everything shown about it stay ONNX
 * outputs): imported ones are named `imported:<id>`, created ones `created:<id>`.
 */
import { DatasetError, MAX_CLASSES, parseCsv, tableFromRecords, type Table } from '#lib/datasets/csv.ts';
import { Expression, ExprError, validName } from '#lib/datasets/expr.ts';
import { Rng } from '#lib/datasets/prng.ts';
import { drawSample, syntheticSource, tableSource, type SampleOptions, type Source } from '#lib/datasets/sampler.ts';
import type { Dataset, DatasetGroup } from '#lib/types.ts';

export const CSV_ROWS = 60;
export const CSV_MIN_TEST = 10;
/** synthetic specs: Python's DEFAULTS */
export const SYNTHETIC_ROWS = 60;
export const SYNTHETIC_TRAIN = 50;
export const DEFAULT_SAMPLES = 20;
/** spec.py's MAX_ROWS: the whole sample runs through the model, with rows × rows attention maps per layer and head */
export const MAX_ROWS = 100;

/** What every spec may set (spec.py's COMMON_KEYS) */
export interface SpecOptions {
	title: string;
	description?: string;
	rows?: number;
	train_size?: number;
	samples?: number;
	seed?: number;
	label_noise?: number;
	balanced?: boolean;
	missing?: number;
}

/** The JSON spec of a csv dataset (as in datasets/*.json, without "file") */
export interface CsvSpec extends SpecOptions {
	source: 'csv';
	target?: string;
	exclude?: string[];
}

export interface FeatureSpec {
	name: string;
	value: string;
}

/** The JSON spec of a synthetic dataset, as in datasets/*.json */
export interface SyntheticSpec extends SpecOptions {
	source: 'synthetic';
	features: FeatureSpec[];
	label: string;
	classes: string[];
}

export interface ResolvedSpec extends SampleOptions {
	samples: number;
	seed: number;
}

const specError = (message: string) => new DatasetError('spec', message);

function integer(spec: SpecOptions, key: 'rows' | 'train_size' | 'samples' | 'seed', fallback: number): number {
	const value = spec[key] ?? fallback;
	if (!Number.isInteger(value)) throw specError(`'${key}' must be an integer, got ${value}`);
	return value;
}

function fraction(spec: SpecOptions, key: 'label_noise' | 'missing'): number {
	const value = spec[key] ?? 0;
	if (!(value >= 0 && value < 1)) throw specError(`'${key}' must be in [0, 1), got ${value}`);
	return value;
}

/** Sizes and options with their defaults, checked as in Python (`available`: a table's rows) */
function resolve(spec: SpecOptions, k: number, rows: number, trainSize: number, available: number | null): ResolvedSpec {
	if (!(rows >= 2 && rows <= MAX_ROWS)) throw specError(`'rows' must be in [2, ${MAX_ROWS}], got ${rows}`);
	const samples = integer(spec, 'samples', DEFAULT_SAMPLES);
	const seed = integer(spec, 'seed', 0);
	if (samples < 1) throw specError(`'samples' must be >= 1, got ${samples}`);
	if (!(seed >= 0 && seed < 2 ** 32)) throw specError(`'seed' must be in [0, 2^32), got ${seed}`);
	const labelNoise = fraction(spec, 'label_noise');
	const missing = fraction(spec, 'missing');
	if (!(k >= 2 && k <= MAX_CLASSES)) throw specError(`needs 2 to ${MAX_CLASSES} classes, got ${k}`);
	const testSize = rows - trainSize;
	if (trainSize < k || testSize < k) {
		throw specError(
			`every class must appear in train and test: with ${k} classes, train size (${trainSize}) and rows − train size (${testSize}) must both be ≥ ${k}`
		);
	}
	if (available !== null && rows > available) throw specError(`the source has only ${available} rows, the spec asks for ${rows}`);
	const balanced = spec.balanced ?? false;
	if (balanced && Math.floor(rows / k) < 2) {
		throw specError(`balanced: ${rows} rows give fewer than 2 per class for ${k} classes`);
	}
	return { rows, trainSize, samples, seed, balanced, labelNoise, missing };
}

/** A csv spec's sizes and options for its table, with the csv defaults; throws DatasetError */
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
	return resolve(spec, k, rows, integer(spec, 'train_size', defaultTrain), n);
}

export function csvTable(records: string[][], spec: CsvSpec): Table {
	return tableFromRecords(records, spec.target, spec.exclude ?? []);
}

/** A parsed synthetic spec: its features, label and class names */
export interface SyntheticParts {
	features: [string, Expression][];
	label: Expression;
	classes: string[];
}

/** A synthetic spec's expressions, parsed and checked as in spec.py; throws DatasetError (with a field) */
export function parseSynthetic(spec: SyntheticSpec): SyntheticParts {
	if (spec.features.length === 0) throw specError("'features' is empty");
	const features: [string, Expression][] = [];
	const names: string[] = [];
	spec.features.forEach(({ name, value }, i) => {
		if (!validName(name)) {
			throw specError(`feature ${i + 1}: '${name}' is not a valid name (letters, digits, _; no function name)`);
		}
		if (names.includes(name)) throw specError(`feature name '${name}' repeats`);
		try {
			features.push([name, new Expression(value, names)]);
		} catch (e) {
			if (e instanceof ExprError) throw specError(`feature ${name}: ${e.message}`);
			throw e;
		}
		names.push(name);
	});
	let label: Expression;
	try {
		label = new Expression(spec.label, names);
	} catch (e) {
		if (e instanceof ExprError) throw specError(`label: ${e.message}`);
		throw e;
	}
	const classes = spec.classes;
	if (!classes.every((c) => c !== '') || new Set(classes).size !== classes.length) {
		throw specError("'classes' must be distinct non-empty strings");
	}
	return { features, label, classes };
}

export function syntheticSpecSource(parts: SyntheticParts): Source {
	return syntheticSource(parts.features, parts.label, parts.classes);
}

export function resolveSynthetic(spec: SyntheticSpec): ResolvedSpec {
	const rows = integer(spec, 'rows', SYNTHETIC_ROWS);
	return resolve(spec, spec.classes.length, rows, integer(spec, 'train_size', SYNTHETIC_TRAIN), null);
}

/** Points the formula creator draws to find the label's classes */
export const DETECT_POINTS = 2000;

/**
 * The classes a label gives: the number of classes is the largest index drawn plus one (over
 * DETECT_POINTS points, seed 0). Throws DatasetError when a feature is not finite or the label is
 * not a class index.
 */
export function detectClasses(features: [string, Expression][], label: Expression): number {
	const rng = new Rng(0);
	let largest = 0;
	for (let i = 0; i < DETECT_POINTS; i++) {
		const env: Record<string, number> = {};
		for (const [name, expression] of features) {
			const value = expression.evaluate(env, rng);
			if (!Number.isFinite(value)) throw specError(`feature ${name} gave ${value}`);
			env[name] = value;
		}
		const y = label.evaluate(env, rng);
		if (!(Number.isInteger(y) && y >= 0)) {
			throw specError(`the label gave ${y}: it must be a class index 0, 1, 2, … (true = 1, false = 0)`);
		}
		if (y >= MAX_CLASSES) throw specError(`the label gave ${y}: at most ${MAX_CLASSES} classes (indices 0 to ${MAX_CLASSES - 1})`);
		largest = Math.max(largest, y);
	}
	if (largest === 0) throw specError('the label is always 0: it needs at least two classes');
	return largest + 1;
}

export type StoredKind = 'imported' | 'created';
export const storedName = (kind: StoredKind, id: string) => `${kind}:${id}`;
/** The kind and id of a dataset stored in the browser, by its name; null for a published one */
export function storedRef(name: string): { kind: StoredKind; id: string } | null {
	const match = /^(imported|created):(.+)$/.exec(name);
	return match ? { kind: match[1] as StoredKind, id: match[2] } : null;
}

function dataset(name: string, group: DatasetGroup, spec: SpecOptions & { source: string }, source: Source,
	featureNames: string[], resolved: ResolvedSpec, formula: string | null): Dataset {
	const samples = [];
	for (let s = resolved.seed; s < resolved.seed + resolved.samples; s++) {
		samples.push({ seed: s, ...drawSample(source, resolved, s) });
	}
	return {
		name,
		title: spec.title,
		description: spec.description ?? '',
		group,
		formula,
		spec: { ...spec },
		feature_names: featureNames,
		class_names: source.classNames,
		train_size: resolved.trainSize,
		samples
	};
}

/** An imported CSV dataset as the app uses it, every sample drawn; throws DatasetError */
export function importedDataset(id: string, spec: CsvSpec, text: string): Dataset {
	const table = csvTable(parseCsv(text), spec);
	const resolved = resolveSpec(spec, table);
	return dataset(storedName('imported', id), 'imported', spec, tableSource(table), table.featureNames, resolved, null);
}

/** A dataset made with the formula creator, every sample drawn; throws DatasetError */
export function createdDataset(id: string, spec: SyntheticSpec): Dataset {
	const parts = parseSynthetic(spec);
	const resolved = resolveSynthetic(spec);
	const names = parts.features.map(([name]) => name);
	return dataset(storedName('created', id), 'created', spec, syntheticSpecSource(parts), names, resolved, `y = ${spec.label}`);
}
