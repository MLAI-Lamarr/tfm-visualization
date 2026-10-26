/**
 * How the flow presents a model's sections. The manifest's structure only says what each section
 * does (its role); these choices are the frontend's own and apply to every model.
 */
import type { SectionRole } from '#lib/types.ts';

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
