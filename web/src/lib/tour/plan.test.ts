/**
 * The guided tour's steps and timing (plan.ts) on the published TabPFN v1 structure (run scripts/publish_web.py
 * first; the structure-dependent cases are skipped without it), plus the easing and the logit lens' share.
 */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { lensShare, lensWidth, lensX } from '#lib/lens.ts';
import type { Manifest } from '#lib/types.ts';
import {
	columnReveal,
	COLUMN_MS,
	ease,
	FLIP_MS,
	keyRow,
	lensDone,
	lensReveal,
	planDuration,
	planLayer,
	sectionPlan,
	tourSteps
} from './plan.ts';

const path = join(__dirname, '../../../static/data/models/tabpfn_v1/manifest.json');
const v1: Manifest | null = existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : null;

describe('timing', () => {
	it('fills slowly, then faster', () => {
		expect(ease(0)).toBe(0);
		expect(ease(1)).toBe(1);
		expect(ease(0.5)).toBeLessThan(0.5);
		expect(ease(0.75) - ease(0.5)).toBeGreaterThan(ease(0.5) - ease(0.25));
		expect(ease(-1)).toBe(0);
		expect(ease(2)).toBe(1);
	});

	it('highlights the train row whose key column is being filled', () => {
		expect(keyRow(0, 60, 50)).toBeNull();
		expect(keyRow(0.5, 60, 50)).toBe(30);
		expect(keyRow(0.9, 60, 50)).toBeNull(); // a test row: no key
		expect(keyRow(1, 60, 50)).toBeNull();
	});

	it('the lens share ends at the last decoder', () => {
		expect(lensShare(-1, 13)).toBe(0);
		expect(lensShare(12, 13)).toBe(1);
		expect(lensWidth(13)).toBe(lensX(12, 13) + 5);
		expect(lensShare(11, 13)).toBeLessThan(lensShare(12, 13) - 0.05); // Out sits apart
	});
});

describe.skipIf(!v1)('TabPFN v1', () => {
	const structure = v1!.structure;
	const section = (id: string) => structure.sections.find((s) => s.id === id)!;

	it('steps: setup, input, one per section, wrap-up', () => {
		const steps = tourSteps(structure);
		expect(steps.map((s) => (s.kind === 'section' ? s.section.id : s.kind))).toEqual([
			'task', 'model', 'dataset', 'input', 'preprocess', 'embedding', 'layer', 'final', 'wrapup'
		]);
	});

	it('every section is explained, with references', () => {
		expect(structure.summary).toBeTruthy();
		for (const s of structure.sections) {
			expect(s.explanation, s.id).toBeTruthy();
			expect(s.references?.length, s.id).toBeGreaterThan(0);
		}
	});

	it('the ICL layer cascades its columns, then flips through layers 2 … 12', () => {
		const plan = sectionPlan(structure, section('layer'));
		expect(plan.columns.map((c) => c.id)).toEqual(['qkv-scores', 'scores', 'probs', 'post_attn', 'mlp_out', 'output']);
		expect(plan.columns.filter((c) => c.keys).map((c) => c.id)).toEqual(['scores', 'probs']);
		expect(plan.flips).toBe(11);
		expect(plan.lensLayers).toBe(12);
		expect(planDuration(plan)).toBe(6 * COLUMN_MS + 11 * FLIP_MS);

		// the first column fills while the second waits
		expect(columnReveal(plan, 0, COLUMN_MS / 2)).toBeCloseTo(0.25);
		expect(columnReveal(plan, 1, COLUMN_MS / 2)).toBe(0);
		expect(planLayer(plan, 6 * COLUMN_MS - 1)).toBe(0);
		// each flip shows the next layer and refills every column
		expect(planLayer(plan, 6 * COLUMN_MS + 1)).toBe(1);
		expect(columnReveal(plan, 5, 6 * COLUMN_MS + FLIP_MS / 2)).toBeCloseTo(0.25);
		expect(planLayer(plan, planDuration(plan))).toBe(11);
		expect(columnReveal(plan, 0, planDuration(plan))).toBe(1);

		// the lens fills one layer per flip, and leaves the final decoder for the prediction step
		expect(lensReveal(plan, 6 * COLUMN_MS - 1)).toBe(0);
		expect(lensReveal(plan, 6 * COLUMN_MS)).toBeCloseTo(lensShare(0, 13));
		expect(lensReveal(plan, 6 * COLUMN_MS + FLIP_MS)).toBeCloseTo(lensShare(1, 13));
		expect(lensReveal(plan, planDuration(plan))).toBeCloseTo(lensDone(12));
		expect(lensDone(12)).toBeLessThan(1);
	});

	it('the prediction section finishes the logit lens column', () => {
		const plan = sectionPlan(structure, section('final'));
		expect(plan.columns.map((c) => c.id)).toEqual(['final', 'logit-lens']);
		expect(plan.flips).toBe(0);
		const start = lensDone(12);
		expect(columnReveal(plan, 1, COLUMN_MS, start)).toBeCloseTo(start); // its turn hasn't come
		expect(columnReveal(plan, 1, 2 * COLUMN_MS, start)).toBe(1);
	});
});
