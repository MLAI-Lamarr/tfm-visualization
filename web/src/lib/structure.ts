/** Lookups in a manifest's structure spec (tfm_viz/structure.py), no computation. */
import type { LogitLens, Section, Structure } from '#lib/types.ts';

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
