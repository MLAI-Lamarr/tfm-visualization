/**
 * What the row dialog shows for one stage and one row: the stage's inputs (from the structure's
 * dataflow), the steps of its breakdown, and its outputs, each as a term that knows where its
 * values come from and which stage produced it (`source`, for walking the computation upstream).
 * Every value is a graph output or the raw input, only indexed here; the color domains are the
 * flow columns' (display only).
 */
import { flowColumns } from '#lib/flow.ts';
import { PER_HEAD, ROW_ATTENTION, rowView, type Selection } from '#lib/renderers/views.ts';
import { at, batchRow, fill, rowMatrix, type MatrixView } from '#lib/tensor.ts';
import type { Section, Stage, Structure, Tensors } from '#lib/types.ts';
import type { ScaleKind } from '#lib/viz/colors.ts';
import { robustMax, rowScaled } from '#lib/viz/domain.ts';
import { nr } from '#lib/numbering.ts';
import { layerCount, lensWords, logitLens, sectionHeading, shapeKind } from '#lib/structure.ts';

/** A stage (or a Q / K / V column, by its column id) of a section, or a layer's logit-lens probe */
export type RowTarget =
	| { kind: 'stage'; section: string; stage: string; layer: number | null }
	| { kind: 'probe'; layer: number };

export type TermValue =
	/** one value per dimension, all rows (the dialog shows one) */
	| {
			kind: 'vector';
			view: MatrixView;
			scale: ScaleKind;
			domain: number;
			colName: (c: number) => string;
			/** colors other than the values (scores: per row, viz/domain.ts rowScaled), on `scale` with `domain` */
			colors?: MatrixView;
	  }
	/** class probabilities, all rows */
	| { kind: 'classes'; view: MatrixView }
	/** kept / dropped per feature, the same for every row */
	| { kind: 'mask'; view: MatrixView }
	/** the row's class label */
	| { kind: 'label' }
	/** no value per row (e.g. inducing points; a cell's token the last row block leaves out) */
	| { kind: 'none'; note: string };

export interface Term {
	id: string;
	title: string;
	formula: string;
	/** where the values come from, e.g. "Layer 2 · Add & norm" */
	origin: string;
	value: TermValue;
	/** the stage that computed it; null for graph inputs */
	source: RowTarget | null;
	/** one head's values (of the selected head) */
	perHead: boolean;
}

export interface RowComputation {
	title: string;
	inputs: Term[];
	steps: Term[];
	outputs: Term[];
	/** for a decoder (a logit-lens probe or the final prediction): every decoder's readout, for the trajectory */
	readout?: Readout;
}

/** One decoder's readout over all rows: a layer's probe, or the final decoder */
export interface ReadoutColumn {
	/** e.g. "Layer 5 probe", "Final decoder" */
	name: string;
	/** axis label, e.g. "L5", "Out" */
	short: string;
	/** what it decodes, e.g. "layer 5's output" */
	reads: string;
	target: RowTarget;
	probs: MatrixView;
	/** test accuracy, NaN without labelled test rows */
	accuracy: number;
	/** the graph's predicted class of a row, where the structure names it (the final output) */
	pred: ((row: number) => number) | null;
}

export interface Readout {
	columns: ReadoutColumn[];
	/** the column this dialog shows */
	current: number;
	/** the readout formula, e.g. "softmax(decoder(output) / 0.8)" */
	formula: string;
	/** what the per-layer decoders are called ("probe", "lens") */
	noun: string;
}

export interface RowData {
	structure: Structure;
	outputs: Tensors;
	/** the head, cell and token shown */
	selection: Selection;
	trainSize: number;
	features: number[][];
	featureNames: string[];
}

export function sameTarget(a: RowTarget, b: RowTarget): boolean {
	if (a.kind === 'probe' || b.kind === 'probe') return a.kind === b.kind && a.layer === b.layer;
	return a.section === b.section && a.stage === b.stage && a.layer === b.layer;
}

export function rowComputation(target: RowTarget, data: RowData): RowComputation | null {
	const computation = compute(target, data);
	if (!computation) return null;
	// a term computed by the shown stage itself (e.g. Q, K, V of their own column) has nothing upstream to show
	const same = (source: RowTarget | null) => !!source && sameTarget(source, target);
	const own = (terms: Term[]) => terms.map((t) => (same(t.source) ? { ...t, source: null } : t));
	return {
		...computation,
		inputs: own(computation.inputs),
		steps: own(computation.steps),
		outputs: own(computation.outputs)
	};
}

function compute(target: RowTarget, data: RowData): RowComputation | null {
	const { structure, outputs, selection, trainSize, features, featureNames } = data;
	const head = selection.head;
	const sections = structure.sections;
	const sectionName = sectionHeading;

	function colNames(cols: number, kind: Stage['kind']) {
		if (kind === 'attention_scores' || kind === 'attention_probs') return (c: number) => `key row ${nr(c)}`;
		if (cols === featureNames.length) return (c: number) => featureNames[c];
		return (c: number) => `dim ${nr(c)}`;
	}

	function value(section: Section, stage: Stage, layer: number | null): TermValue {
		const t = outputs[fill(stage.output, layer ?? 0)];
		const kind = shapeKind(structure, section, stage);
		if (kind === 'feature_mask') return { kind: 'mask', view: batchRow(t) };
		if (kind === 'class_probs') return { kind: 'classes', view: rowMatrix(t) };
		if (kind === 'head_scalars') {
			// one value per head, the same for every row
			const scalar: MatrixView = { rows: features.length, cols: 1, get: () => at(t, 0, head) };
			return { kind: 'vector', view: scalar, scale: 'diverging', domain: Math.abs(at(t, 0, head)) || 1, colName: () => 'value' };
		}
		if (kind === 'head_channels') {
			// one vector per head, the same for every row
			const channels: MatrixView = { rows: features.length, cols: t.dims[2], get: (_r, c) => at(t, 0, head, c) };
			return { kind: 'vector', view: channels, scale: 'diverging', domain: robustMax(channels) || 1, colName: (c) => `channel ${nr(c)}` };
		}
		const view = rowView(kind, t, selection);
		if (!view) {
			const points = kind === 'point_vectors' || kind === 'point_head_vectors';
			return { kind: 'none', note: points ? 'inducing points, not rows: see the enlarged stage' : 'only the readout tokens here' };
		}
		const attention = ['attention_scores', 'attention_probs', 'token_attention', 'row_point_attention', 'point_row_attention'];
		if (kind === 'attention_scores') {
			// colored per query row, like the scores matrix: the softmax ignores a row's common offset
			return { kind: 'vector', view, colors: rowScaled(view, trainSize), scale: 'sequential', domain: 1, colName: colNames(view.cols, kind) };
		}
		return {
			kind: 'vector',
			view,
			scale: ROW_ATTENTION.has(kind) || kind === 'attention_probs' || kind === 'induced_attention' ? 'sequential' : 'diverging',
			domain: robustMax(view, kind === 'attention_probs' || kind === 'induced_attention' ? trainSize : view.cols),
			colName: attention.includes(kind) && !kind.startsWith('attention') ? keyNames(kind) : colNames(view.cols, kind)
		};
	}

	/** names of the keys of the attention kinds that are not over rows */
	function keyNames(kind: Stage['kind']) {
		return kind === 'token_attention' ? (c: number) => `token ${nr(c)}` : (c: number) => `inducing point ${nr(c)}`;
	}

	/** the dialog target of a stage: its Q / K / V column if it has one */
	function targetOf(section: Section, stage: Stage, layer: number | null): RowTarget {
		const column = flowColumns(section.stages).find(
			(c) => c.kind === 'qkv' && [c.query, c.key, c.value].includes(stage)
		);
		return { kind: 'stage', section: section.id, stage: column?.id ?? stage.id, layer };
	}

	function stageTerm(section: Section, stage: Stage, layer: number | null, formula = ''): Term {
		return {
			id: `${section.id}/${stage.id}/${layer}`,
			title: stage.title,
			formula,
			origin: `${sectionName(section, layer)} · ${stage.title}`,
			value: value(section, stage, layer),
			source: targetOf(section, stage, layer),
			perHead: PER_HEAD.has(stage.kind)
		};
	}

	const rawTerm = (): Term => {
		const view: MatrixView = { rows: features.length, cols: featureNames.length, get: (r, c) => features[r][c] };
		return {
			id: 'input/x',
			title: 'x',
			formula: '',
			origin: 'Input · raw features',
			value: { kind: 'vector', view, scale: 'diverging', domain: robustMax(view), colName: (c) => featureNames[c] },
			source: null,
			perHead: false
		};
	};

	const labelTerm: Term = {
		id: 'input/y',
		title: 'y',
		formula: '',
		origin: 'Input · label',
		value: { kind: 'label' },
		source: null,
		perHead: false
	};

	/** what a section's stages read as "input": the previous layer's or section's output, or the graph input */
	function sectionInput(index: number, layer: number | null): Term[] {
		const section = sections[index];
		let terms: Term[];
		if (section.per_layer && layer !== null && layer > 0) {
			terms = [stageTerm(section, section.stages.at(-1)!, layer - 1)];
		} else if (index > 0) {
			const previous = sections[index - 1];
			terms = [stageTerm(previous, previous.stages.at(-1)!, previous.per_layer ? layerCount(previous) - 1 : null)];
		} else {
			terms = [rawTerm()];
		}
		// the embedding also reads the train rows' labels
		return section.role === 'embedding' ? [...terms, labelTerm] : terms;
	}

	function resolve(index: number, ref: string, layer: number | null): Term[] {
		if (ref === 'input') return sectionInput(index, layer);
		const section = sections[index];
		const stage = section.stages.find((s) => s.id === ref);
		return stage ? [stageTerm(section, stage, layer)] : [];
	}

	/** every layer's probe and the final decoder, like the logit lens column */
	function readout(current: number): Readout | undefined {
		const prediction = sections.find((s) => s.role === 'prediction');
		const final = prediction?.stages.at(-1);
		if (!prediction || !final) return undefined;
		const lensInfo = logitLens(structure);
		const count = lensInfo?.count ?? 0;
		const { probs, accuracy } = lensInfo?.lens ?? { probs: '', accuracy: '' };
		const pred = outputs[structure.final.pred];
		const words = lensWords(structure);
		const columns: ReadoutColumn[] = [
			...Array.from({ length: count }, (_, l) => ({
				name: `Layer ${nr(l)} ${words.noun}`,
				short: `L${nr(l)}`,
				reads: `layer ${nr(l)}'s output`,
				target: { kind: 'probe', layer: l } as RowTarget,
				probs: rowMatrix(outputs[fill(probs, l)]),
				accuracy: at(outputs[fill(accuracy, l)], 0),
				pred: null
			})),
			{
				name: 'Final decoder',
				short: 'Out',
				reads: `the last layer's output`,
				target: { kind: 'stage', section: prediction.id, stage: final.id, layer: null },
				probs: rowMatrix(outputs[structure.final.probs]),
				accuracy: at(outputs[structure.final.accuracy], 0),
				pred: (row) => at(pred, row, 0)
			}
		];
		return { columns, current: current < 0 ? columns.length - 1 : current, formula: final.formula, noun: words.noun };
	}

	if (target.kind === 'probe') {
		const lensInfo = logitLens(structure);
		if (!lensInfo) return null;
		const section = lensInfo.section;
		const probs = outputs[fill(lensInfo.lens.probs, target.layer)];
		const words = lensWords(structure);
		return {
			title: `Logit lens · layer ${nr(target.layer)} ${words.noun}`,
			inputs: [stageTerm(section, section.stages.at(-1)!, target.layer)],
			steps: [],
			outputs: [
				{
					id: `probe/${target.layer}`,
					title: `Layer ${nr(target.layer)} ${words.noun}`,
					formula: words.formula(nr(target.layer)),
					origin: words.what(nr(target.layer)),
					value: { kind: 'classes', view: rowMatrix(probs) },
					source: null,
					perHead: false
				}
			],
			readout: readout(target.layer)
		};
	}

	const index = sections.findIndex((s) => s.id === target.section);
	if (index < 0) return null;
	const section = sections[index];
	const layer = section.per_layer ? target.layer : null;
	const title = (stage: string) => `${sectionName(section, layer)} · ${stage}`;
	const dedupe = (terms: Term[]) => terms.filter((t, i) => terms.findIndex((o) => o.id === t.id) === i);

	const column = flowColumns(section.stages).find((c) => c.id === target.stage);
	if (column?.kind === 'qkv') {
		const stages = [column.query, column.key, column.value];
		// the steps of Q, K and V (their breakdowns without the last step, which is the output itself)
		const steps = stages.flatMap((s) => (s.breakdown ?? []).slice(0, -1).map((step) => stageTerm(section, step, layer, step.formula)));
		return {
			title: title(stages.map((s) => s.title).join(' / ')),
			inputs: dedupe(stages.flatMap((s) => Object.values(s.inputs ?? {}).flatMap((ref) => resolve(index, ref, layer)))),
			steps: dedupe(steps).map((term) => ({ ...term, source: null })),
			outputs: stages.map((s) => stageTerm(section, s, layer, s.formula))
		};
	}

	const stage = section.stages.find((s) => s.id === target.stage);
	if (!stage) return null;
	const inputs = stage.inputs ?? {};

	if (stage.breakdown?.length) {
		// breakdown steps named like an input slot are that input; the last step is the stage's output
		const slots = new Set(Object.keys(inputs));
		const steps = stage.breakdown.map((step) => ({ step, term: stageTerm(section, step, layer, step.formula) }));
		const asInput = steps.filter(({ step }) => slots.has(step.id));
		return {
			title: title(stage.title),
			inputs: asInput.map(({ step, term }) => {
				const upstream = resolve(index, inputs[step.id as keyof typeof inputs]!, layer)[0];
				return { ...term, formula: '', origin: upstream?.origin ?? term.origin, source: upstream?.source ?? null };
			}),
			steps: steps.slice(0, -1).filter((s) => !asInput.includes(s)).map(({ term }) => ({ ...term, source: null })),
			outputs: [{ ...steps.at(-1)!.term, source: null }]
		};
	}

	return {
		title: title(stage.title),
		inputs: dedupe(Object.values(inputs).flatMap((ref) => resolve(index, ref, layer))),
		steps: [],
		outputs: [{ ...stageTerm(section, stage, layer, stage.formula), source: null }],
		readout: section.role === 'prediction' && stage.kind === 'class_probs' ? readout(-1) : undefined
	};
}
