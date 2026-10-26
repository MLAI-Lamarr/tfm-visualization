/**
 * The flow's columns for a section, derived from the structure's dataflow: the query and key
 * feeding an attention's scores {query, key}, and the value feeding its context {probs, value},
 * share one column with three sub-strips per row. Every other stage is a column of its own.
 */
import type { Stage } from '#lib/types.ts';

export type FlowColumn =
	| { kind: 'stage'; id: string; stage: Stage }
	| { kind: 'qkv'; id: string; query: Stage; key: Stage; value: Stage };

export function flowColumns(stages: Stage[]): FlowColumn[] {
	const byId = new Map(stages.map((s) => [s.id, s]));
	const groups: Extract<FlowColumn, { kind: 'qkv' }>[] = [];
	for (const scores of stages.filter((s) => s.kind === 'attention_scores')) {
		const probs = stages.find((s) => s.kind === 'attention_probs' && s.inputs?.scores === scores.id);
		const context = stages.find((s) => s.kind === 'attention_context' && s.inputs?.probs === probs?.id);
		const [query, key, value] = [scores.inputs?.query, scores.inputs?.key, context?.inputs?.value].map((id) =>
			id === undefined ? undefined : byId.get(id)
		);
		if (query && key && value) groups.push({ kind: 'qkv', id: `qkv-${scores.id}`, query, key, value });
	}
	const out: FlowColumn[] = [];
	for (const stage of stages) {
		const group = groups.find((g) => [g.query, g.key, g.value].includes(stage));
		if (!group) out.push({ kind: 'stage', id: stage.id, stage });
		else if (!out.includes(group)) out.push(group);
	}
	return out;
}

/** The stage a column takes its part (sub-heading) and title position from */
export const leadStage = (column: FlowColumn) => (column.kind === 'qkv' ? column.query : column.stage);
