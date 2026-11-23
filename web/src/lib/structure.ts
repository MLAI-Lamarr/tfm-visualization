/** Lookups in a manifest's structure spec (tfm_viz/structure.py), no computation. */
import { nr } from '#lib/numbering.ts';
import { at, fill } from '#lib/tensor.ts';
import type { Kind, LensSource, LogitLens, Section, Stage, Structure, Task, TensorData, Tensors } from '#lib/types.ts';

/** how many layers a per-layer section has (0 for other sections) */
export const layerCount = (section: Section): number => (section.per_layer ? (section.layers?.count ?? 0) : 0);

/** the heads of a section's per-head stages */
export const headCount = (section: Section | undefined): number => section?.layers?.heads ?? 1;

/** A section's heading with its layer: "ICL layer 3", "Compression layer 2 · columns" (the number follows
 * "layer"); a section that is not per layer, or no layer, keeps its title */
export function sectionHeading(section: Section, layer: number | null): string {
	if (!section.per_layer || layer === null) return section.title;
	const [name, ...part] = section.title.split(' · ');
	return [`${name} ${nr(layer)}`, ...part].join(' · ');
}

/** the logit lens and the per-layer section its readouts belong to, or null without one */
export function logitLens(structure: Structure): { lens: LogitLens; section: Section; count: number } | null {
	const lens = structure.logit_lens;
	const section = lens && structure.sections.find((s) => s.id === lens.section);
	return lens && section ? { lens, section, count: layerCount(section) } : null;
}

/** what the model predicts (absent in older manifests = classification) */
export const taskOf = (structure: Structure): Task => structure.task ?? 'classification';

/** One decoder's readout over all rows: a layer's logit-lens decoder (`layer`) or the final decoder (null) */
export type Decoder =
	| {
			task: 'classification';
			layer: number | null;
			/** (rows, batch, classes) */
			probs: TensorData;
			/** test accuracy, NaN without labelled test rows */
			accuracy: number;
			/** (rows, batch) the graph's predicted class: the final decoder only */
			pred: TensorData | null;
	  }
	| {
			task: 'regression';
			layer: number | null;
			/** (rows, batch) ŷ = the mean of the quantiles, and the 10% / 90% quantiles, in target units */
			pred: TensorData;
			lower: TensorData;
			upper: TensorData;
			/** (rows, batch, quantiles) ascending */
			quantiles: TensorData;
			/** (rows, batch): the final decoder only */
			median: TensorData | null;
			/** over the labelled test rows, NaN without */
			r2: number;
			rmse: number;
	  };

/** The output names of every logit-lens decoder (L1 … Ln) and the final decoder (last), by task */
export function decoderNames(structure: Structure): { layer: number | null; names: Record<string, string> }[] {
	const info = logitLens(structure);
	const { section: _section, source: _source, ...lens } = info?.lens ?? { section: '', source: 'trained' };
	return [
		...Array.from({ length: info?.count ?? 0 }, (_, l) => ({
			layer: l as number | null,
			names: Object.fromEntries(Object.entries(lens).map(([key, name]) => [key, fill(name as string, l)]))
		})),
		{ layer: null, names: { ...structure.final } as Record<string, string> }
	];
}

/** Every decoder's outputs, indexed from the run's outputs (L1 … Ln, then the final decoder) */
export function decoders(structure: Structure, outputs: Tensors): Decoder[] {
	const regression = taskOf(structure) === 'regression';
	return decoderNames(structure).map(({ layer, names }): Decoder => {
		const final = layer === null;
		return regression
			? {
					task: 'regression',
					layer,
					pred: outputs[names.pred],
					lower: outputs[names.lower],
					upper: outputs[names.upper],
					quantiles: outputs[names.quantiles],
					median: final ? outputs[names.median] : null,
					r2: at(outputs[names.r2], 0),
					rmse: at(outputs[names.rmse], 0)
				}
			: {
					task: 'classification',
					layer,
					probs: outputs[names.probs],
					accuracy: at(outputs[names.accuracy], 0),
					pred: final ? outputs[names.pred] : null
				};
	});
}

/** The regression decoder whose quantiles are output `name` (a quantiles stage's summary), or undefined */
export function quantileDecoder(structure: Structure, outputs: Tensors, name: string) {
	const index = decoderNames(structure).findIndex((d) => d.names.quantiles === name);
	const decoder = index < 0 ? undefined : decoders(structure, outputs)[index];
	return decoder?.task === 'regression' ? decoder : undefined;
}

/** a stage with a residual (skip connection): its `x` input, else undefined (add & norm, residual add) */
export const residualInput = (stage: Stage): string | undefined => stage.inputs?.x;

/** How the UI names a logit lens' per-layer decoders */
export interface LensWords {
	/** a decoder, e.g. "probe" in "Layer 5 probe" */
	noun: string;
	/** what each decoder is, for explanations ("…decoder trained on layer 5's output") */
	what: (layer: number | string) => string;
	/** the formula of one decoder, LaTeX */
	formula: (layer: number | string) => string;
}

export const LENS_WORDS: Record<LensSource, LensWords> = {
	trained: {
		noun: 'probe',
		what: (layer) => `a decoder trained on layer ${layer}'s output`,
		formula: (layer) => `p = \\operatorname{probe}_{${layer}}(x_{${layer}})`
	},
	final_head: {
		noun: 'lens',
		what: (layer) => `the model's own final head applied to layer ${layer}'s output (untrained: the raw logit lens)`,
		formula: (layer) => `p = \\operatorname{softmax}(\\operatorname{head}(\\operatorname{norm}(x_{${layer}})))`
	}
};

/** a regression model's own head per layer: sorted quantiles in target units */
const REGRESSION_HEAD = (layer: number | string) =>
	`q = \\operatorname{sort}(\\operatorname{head}(\\operatorname{norm}(x_{${layer}}))) \\cdot \\sigma_y + \\mu_y`;

/** the words for the structure's logit lens (a trained probe's if it has none); the formula follows the task */
export function lensWords(structure: Structure): LensWords {
	const words = LENS_WORDS[structure.logit_lens?.source ?? 'trained'];
	return taskOf(structure) === 'regression' && structure.logit_lens?.source === 'final_head'
		? { ...words, formula: REGRESSION_HEAD }
		: words;
}

/**
 * The shape kind of a stage's output: a residual add has the shape of its x (followed back through
 * the section, and through "input" to the previous section's output); every other kind is its own.
 */
export function shapeKind(structure: Structure, section: Section, stage: Stage): Kind {
	let current = stage;
	let index = structure.sections.indexOf(section);
	for (let hops = 0; current.kind === 'residual_add' && hops < 100; hops++) {
		const x = current.inputs?.x;
		if (x === undefined) break;
		if (x === 'input') {
			if (index <= 0) return 'row_vectors'; // the raw features
			index -= 1;
			current = structure.sections[index].stages.at(-1)!;
		} else {
			const next = structure.sections[index].stages.find((s) => s.id === x);
			if (!next) break;
			current = next;
		}
	}
	return current.kind === 'residual_add' ? 'row_vectors' : current.kind;
}

/** Cells (feature groups) of a run, for models with one token per feature group */
export interface Cells {
	/** valid cells */
	count: number;
	/** readout tokens before the cells in token kinds */
	readout: number;
	/** the original feature indices a cell groups */
	features: (cell: number) => number[];
}

/** The run's cells (batch member 0), or null for models without them */
export function cells(structure: Structure, outputs: Tensors): Cells | null {
	const spec = structure.cells;
	const features = spec && outputs[spec.features];
	const count = spec && outputs[spec.count];
	if (!spec || !features || !count) return null;
	const section = structure.sections.find((s) => s.id === spec.section);
	const group = features.dims[2];
	return {
		count: at(count, 0),
		readout: section?.tokens?.readout ?? 0,
		features: (cell) =>
			Array.from({ length: group }, (_, g) => at(features, 0, cell, g)).filter((f) => f >= 0)
	};
}

/** "Cell 3 · sepal length, petal width, …" */
export function cellLabel(cells: Cells, cell: number, featureNames: string[]): string {
	return `Cell ${nr(cell)} · ${cells.features(cell).map((f) => featureNames[f] ?? `x${nr(f)}`).join(', ')}`;
}

/** "CLS 2" for the readout tokens, else the cell's label */
export function tokenLabel(cells: Cells, token: number, featureNames: string[]): string {
	return token < cells.readout ? `CLS ${nr(token)}` : cellLabel(cells, token - cells.readout, featureNames);
}
