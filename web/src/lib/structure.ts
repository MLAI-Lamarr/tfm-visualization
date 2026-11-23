/** Lookups in a manifest's structure spec (tfm_viz/structure.py), no computation. */
import { nr } from '#lib/numbering.ts';
import { at } from '#lib/tensor.ts';
import type { Kind, LensSource, LogitLens, Section, Stage, Structure, Tensors } from '#lib/types.ts';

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
		formula: (layer) => `p = \\operatorname{softmax}(\\operatorname{head}(\\operatorname{RMSNorm}(x_{${layer}})))`
	}
};

/** the words for the structure's logit lens (a trained probe's if it has none) */
export const lensWords = (structure: Structure): LensWords => LENS_WORDS[structure.logit_lens?.source ?? 'trained'];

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
