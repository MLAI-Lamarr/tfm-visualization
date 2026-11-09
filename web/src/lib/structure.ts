/** Lookups in a manifest's structure spec (tfm_viz/structure.py), no computation. */
import type { LensSource, LogitLens, Section, Stage, Structure } from '#lib/types.ts';

/** how many layers a per-layer section has (0 for other sections) */
export const layerCount = (section: Section): number => (section.per_layer ? (section.layers?.count ?? 0) : 0);

/** the heads of a section's per-head stages */
export const headCount = (section: Section | undefined): number => section?.layers?.heads ?? 1;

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
	/** the formula of one decoder */
	formula: (layer: number | string) => string;
}

export const LENS_WORDS: Record<LensSource, LensWords> = {
	trained: {
		noun: 'probe',
		what: (layer) => `a decoder trained on layer ${layer}'s output`,
		formula: (layer) => `probe_${layer}(output) → class probabilities`
	},
	final_head: {
		noun: 'lens',
		what: (layer) => `the model's own final head applied to layer ${layer}'s output (untrained: the raw logit lens)`,
		formula: () => 'head(norm(output)) → class probabilities'
	}
};

/** the words for the structure's logit lens (a trained probe's if it has none) */
export const lensWords = (structure: Structure): LensWords => LENS_WORDS[structure.logit_lens?.source ?? 'trained'];
