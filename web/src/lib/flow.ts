/**
 * The flow's columns for a section, derived from the structure's dataflow: the query and key
 * feeding an attention's scores {query, key}, and the value feeding its context {probs, value},
 * share one column with three sub-strips per row. An attention's context and what is computed
 * only from it (the attention output) are not in the flow; the attention's dialog shows them.
 *
 * Parts over cells or tokens (cellular parts: their columns show every cell side by side, so each
 * one is wide) keep only their input, their attention and their output: the stages in between
 * fold into the next column that stays (its dialog shows them as steps). The maps an
 * induced attention is computed from fold into it. A token part whose tokens are built from the
 * previous part's output takes that output in: the tokens column stands for both.
 * Every other stage is a column of its own.
 */
import type { Kind, Stage } from '#lib/types.ts';

export type FlowColumn =
	| { kind: 'stage'; id: string; stage: Stage; folded: Stage[] }
	| { kind: 'qkv'; id: string; query: Stage; key: Stage; value: Stage };

/** Kinds that make a part cellular */
const CELLULAR = new Set<Kind>([
	'cell_vectors',
	'token_vectors',
	'token_attention',
	'induced_attention',
	'point_row_attention',
	'row_point_attention'
]);
/** The attention a cellular part shows */
const PART_ATTENTION = new Set<Kind>(['token_attention', 'induced_attention', 'point_row_attention', 'row_point_attention']);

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
	const hidden = new Set(stages.filter((s) => s.kind === 'attention_probs').flatMap((p) => afterAttention(stages, p)));
	const kept = keptStages(stages);
	const out: FlowColumn[] = [];
	let folded: Stage[] = [];
	for (const stage of stages.filter((s) => !hidden.has(s))) {
		if (!kept.has(stage)) {
			folded.push(stage);
			continue;
		}
		const group = groups.find((g) => [g.query, g.key, g.value].includes(stage));
		if (!group) out.push({ kind: 'stage', id: stage.id, stage, folded });
		else if (!out.includes(group)) out.push(group);
		folded = [];
	}
	return out;
}

/** The stages that are columns: all but the steps inside cellular parts */
function keptStages(stages: Stage[]): Set<Stage> {
	const parts: Stage[][] = [];
	for (const stage of stages) {
		const last = parts.at(-1);
		if (last && last[0].part === stage.part) last.push(stage);
		else parts.push([stage]);
	}
	const kept = new Set(stages);
	const feedsInduced = new Set(
		stages.filter((s) => s.kind === 'induced_attention').flatMap((s) => Object.values(s.inputs ?? {}))
	);
	parts.forEach((part, i) => {
		if (!part.some((s) => CELLULAR.has(s.kind))) return;
		part.forEach((s, j) => {
			const attention = PART_ATTENTION.has(s.kind) && !feedsInduced.has(s.id);
			if (j > 0 && j < part.length - 1 && !attention) kept.delete(s);
		});
		// the tokens column takes in the previous part's output it is built from
		const previous = parts[i - 1];
		if (previous && part[0].kind === 'token_vectors' && part[0].inputs?.from === previous.at(-1)!.id) {
			if (previous.length > 1) kept.delete(previous.at(-1)!);
		}
	});
	return kept;
}

/** What follows an attention's probabilities outside the flow: its context and the stages computed only from it */
export function afterAttention(stages: Stage[], probs: Stage): Stage[] {
	const context = stages.find((s) => s.kind === 'attention_context' && s.inputs?.probs === probs.id);
	if (!context) return [];
	const out = [context];
	for (const s of stages) if (out.some((o) => o.id === s.inputs?.from)) out.push(s);
	return out;
}

/** The stage a column takes its part (sub-heading) and title position from */
export const leadStage = (column: FlowColumn) => (column.kind === 'qkv' ? column.query : column.stage);
