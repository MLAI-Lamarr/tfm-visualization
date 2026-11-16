/**
 * The flow's columns per section of the published models (run scripts/publish_web.py first;
 * skipped without them): Kumo's cell and token parts keep their input, attention and output, and
 * fold the other steps into the next column; TabPFN v1's layer keeps every column.
 */
import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { flowColumns, type FlowColumn } from '#lib/flow.ts';
import type { Manifest } from '#lib/types.ts';

const MODELS = join(__dirname, '../../static/data/models');
const manifest = (model: string): Manifest | null => {
	const path = join(MODELS, model, 'manifest.json');
	return existsSync(path) ? JSON.parse(readFileSync(path, 'utf8')) : null;
};
const columns = (m: Manifest, section: string) => flowColumns(m.structure.sections.find((s) => s.id === section)!.stages);
const ids = (cols: FlowColumn[]) => cols.map((c) => c.id);
const folded = (cols: FlowColumn[], id: string) => {
	const column = cols.find((c) => c.id === id);
	return column?.kind === 'stage' ? column.folded.map((s) => s.id) : null;
};

const kumo = manifest('kumo_tabular');
const v1 = manifest('tabpfn_v1');

describe.skipIf(!kumo)('Kumo Tabular', () => {
	it('encoder: cells, column attention, tokens, token attention, output', () => {
		const cols = columns(kumo!, 'encoder');
		expect(ids(cols)).toEqual(['cells_in', 'col_attention', 'tokens', 'row_probs', 'row_output']);
		// the maps the rollout is computed from fold into it
		expect(folded(cols, 'col_attention')).toEqual(['inducing', 'col_probs']);
		// the tokens column takes in the column block's output
		expect(folded(cols, 'tokens')).toEqual(['col_attn_out', 'col_residual', 'col_mlp', 'col_output']);
		expect(folded(cols, 'row_output')).toEqual(['row_attn_out', 'row_residual', 'row_mlp']);
	});

	it('cell embedding and the ICL layer keep every column', () => {
		expect(ids(columns(kumo!, 'cells'))).toEqual(['cell_tokens', 'cells']);
		expect(ids(columns(kumo!, 'layer'))).toEqual(['qkv-scores', 'scores', 'probs', 'attn_residual', 'mlp_out', 'output']);
	});
});

describe.skipIf(!v1)('TabPFN v1', () => {
	it('nothing folds', () => {
		for (const section of v1!.structure.sections) {
			for (const column of flowColumns(section.stages)) if (column.kind === 'stage') expect(column.folded).toEqual([]);
		}
	});
});
