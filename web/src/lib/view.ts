/**
 * How the flow presents a model's sections. The manifest's structure only says what each section
 * does (its role); these choices are the frontend's own and apply to every model.
 */
import type { Module, Section, SectionRole } from '#lib/types.ts';

export interface SectionView {
	/** start collapsed to one summary column (its output) */
	collapsed: boolean;
	/** add the per-row logit lens: every layer's probe prediction and the accuracy per layer */
	logitLens: boolean;
}

export const SECTION_VIEW: Record<SectionRole, SectionView> = {
	preprocessing: { collapsed: true, logitLens: false },
	embedding: { collapsed: false, logitLens: false },
	layer: { collapsed: false, logitLens: false },
	prediction: { collapsed: false, logitLens: true }
};

/** The module titles, the same for every model (the structure gives each model's descriptions) */
export const MODULE_TITLE: Record<Module, string> = {
	input: 'Input Module',
	compression: 'Compression Module',
	icl: 'ICL Module',
	output: 'Output Module'
};

/** Consecutive sections grouped by module (the structure guarantees each module is one run) */
export function moduleGroups(sections: Section[]): { module: Module; sections: Section[] }[] {
	const out: { module: Module; sections: Section[] }[] = [];
	for (const section of sections) {
		const last = out.at(-1);
		if (last?.module === section.module) last.sections.push(section);
		else out.push({ module: section.module, sections: [section] });
	}
	return out;
}
