/**
 * Every formula is LaTeX that KaTeX typesets: the structure specs of the published models (run
 * scripts/publish_web.py first; skipped without them) and the logit lens' own formulas.
 */
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import katex from 'katex';
import { describe, expect, it } from 'vitest';
import { LENS_WORDS } from '#lib/structure.ts';
import type { Manifest, Stage } from '#lib/types.ts';

const MODELS = join(__dirname, '../../static/data/models');
const published = existsSync(MODELS) ? readdirSync(MODELS) : [];

const typeset = (tex: string) => katex.renderToString(tex, { throwOnError: true, strict: 'error' });

describe.skipIf(published.length === 0)('published structure formulas', () => {
	for (const model of published) {
		it(`${model}: every stage and breakdown step`, () => {
			const manifest: Manifest = JSON.parse(readFileSync(join(MODELS, model, 'manifest.json'), 'utf8'));
			const stages = manifest.structure.sections.flatMap((s) => s.stages.flatMap((st: Stage) => [st, ...(st.breakdown ?? [])]));
			expect(stages.length).toBeGreaterThan(0);
			for (const stage of stages) {
				expect(() => typeset(stage.formula), `${model} ${stage.id}: ${stage.formula}`).not.toThrow();
			}
		});
	}
});

it('logit lens formulas', () => {
	for (const words of Object.values(LENS_WORDS)) expect(() => typeset(words.formula(5))).not.toThrow();
});
