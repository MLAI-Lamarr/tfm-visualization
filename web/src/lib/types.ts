/**
 * Shapes of the files scripts/publish_web.py writes to static/data/. The manifest's `structure`
 * says what the graph computes (see tfm_viz/structure.py); how it is shown is decided here, in
 * renderers/index.ts (kind -> renderer) and view.ts (section role -> presentation).
 * tests/test_structure.py checks that Kind, Slot, SectionRole, Module, LensSource, InputBinding, Task and ReferenceSource match the Python side.
 */

/** What an output tensor is (shape kinds) or how it was computed (operation kinds) */
export type Kind =
	| 'row_vectors' // (rows, batch, dim)
	| 'feature_mask' // (batch, features) bool
	| 'head_vectors' // (batch, heads, rows, dim)
	| 'class_probs' // (rows, batch, classes)
	| 'target_values' // (rows, batch) one number per row (regression target or prediction)
	| 'quantiles' // (rows, batch, quantiles) a predicted distribution per row, ascending
	| 'head_channels' // (batch, heads, dim) one vector per head (a per-channel scale)
	| 'query' // (batch, heads, rows, dim)
	| 'key'
	| 'value'
	| 'attention_scores' // (batch, heads, rows, rows) {query, key}, before the softmax
	| 'attention_probs' // (batch, heads, rows, rows) {scores}, rows sum to 1
	| 'attention_context' // (batch, heads, rows, dim) {probs, value}
	| 'add_norm' // (rows, batch, dim) {x, sublayer}, x is the residual
	| 'residual_add' // the shape of x {x, sublayer}: x + sublayer (pre-norm blocks)
	| 'head_scalars' // (batch, heads) one number per head
	| 'cell_vectors' // (rows, batch, cells, dim) one vector per row and cell (feature group)
	| 'cell_head_vectors' // (batch, cells, heads, rows, dim)
	| 'token_vectors' // (rows, batch, tokens, dim) the tokens of a row: readout tokens, then cells
	| 'token_head_vectors' // (rows, batch, heads, tokens, dim)
	| 'token_attention' // (rows, batch, heads, tokens, tokens) attention within each row
	| 'point_vectors' // (batch, cells, points, dim) learned (inducing) points per cell
	| 'point_head_vectors' // (batch, cells, heads, points, dim)
	| 'point_row_attention' // (batch, cells, heads, points, rows) points attend to rows
	| 'row_point_attention' // (batch, cells, heads, rows, points) rows attend to points
	| 'induced_attention'; // (batch, cells, rows, rows) {to_points, from_points}, rollout through the points
/** Input slots of the kinds: shape kinds and query / key / value take `from` */
export type Slot = 'from' | 'query' | 'key' | 'scores' | 'probs' | 'value' | 'x' | 'sublayer' | 'to_points' | 'from_points';
/** What a section of the forward pass does */
export type SectionRole = 'preprocessing' | 'embedding' | 'layer' | 'prediction';
/** The module a section belongs to, in forward-pass order (compression is optional) */
export type Module = 'input' | 'compression' | 'icl' | 'output';
/** Where a logit lens' per-layer readouts come from */
export type LensSource = 'trained' | 'final_head';
/** Where a section's explanation comes from */
export type ReferenceSource = 'paper' | 'blog' | 'code';
/** A place in a model's paper, blog post or code (the guided tour) */
export interface Reference {
	source: ReferenceSource;
	label: string;
	url: string;
}
/** What a graph input means, i.e. how the UI fills it */
export type InputBinding = 'features' | 'labels' | 'targets' | 'train_size' | 'num_classes' | 'default_layer_weights';
/** What the model predicts */
export type Task = 'classification' | 'regression';

export interface Stage {
	id: string;
	title: string;
	/** ONNX output name; "{layer}" is replaced by the layer index in per-layer sections */
	output: string;
	kind: Kind;
	/** LaTeX (KaTeX), e.g. "Q = x W_Q" */
	formula: string;
	/** what the stage is computed from: an earlier stage id of the section, or "input" */
	inputs?: Partial<Record<Slot, string>>;
	/** sub-block of the forward pass (e.g. Attention, MLP); consecutive stages with the same part belong together */
	part?: string;
	/** the steps that compute this stage, in order */
	breakdown?: Stage[];
}

export interface Section {
	id: string;
	title: string;
	role: SectionRole;
	module: Module;
	per_layer: boolean;
	stages: Stage[];
	/** per-layer sections: their layer count and the heads of their per-head stages */
	layers?: { count: number; heads: number };
	/** token sections: the first `readout` tokens are readout tokens, then one per cell */
	tokens?: { readout: number };
	/** what the section does, in plain words, and where the source says so (the guided tour); absent in an older export */
	explanation?: string;
	references?: Reference[];
}

/** A classification decoder's outputs: class probabilities and test accuracy (the final one also the predicted class) */
export interface ClassOutputs {
	probs: string;
	accuracy: string;
}

/** A regression decoder's outputs: ŷ (the mean of the quantiles), the 10% / 90% quantiles, the sorted
 * quantiles in target units, test R² and RMSE (the final one also the median) */
export interface RegressionOutputs {
	pred: string;
	lower: string;
	upper: string;
	quantiles: string;
	r2: string;
	rmse: string;
}

/** A readout per layer of a per-layer section ("{layer}" in the output names); its keys follow the task */
export type LogitLens = { section: string; source: LensSource } & (ClassOutputs | RegressionOutputs);

export interface Structure {
	/** absent = classification */
	task?: Task;
	inputs: Record<string, InputBinding>;
	/** max_classes: classifiers only */
	limits: { max_features: number; max_classes?: number };
	/** the final decoder's outputs, by task */
	final: (ClassOutputs & { pred: string }) | (RegressionOutputs & { median: string });
	logit_lens?: LogitLens;
	/** models with one token per feature group: the outputs (batch, cells, group) original feature
	 * index of each cell's members (-1 = unused cell) and (batch,) the number of valid cells */
	cells?: { section: string; features: string; count: string };
	/** what each module the sections use does in this model */
	modules: Partial<Record<Module, { description: string }>>;
	sections: Section[];
	/** one line: what the model is (the guided tour); absent in an older export */
	summary?: string;
}

export interface TensorInfo {
	name: string;
	dtype: string;
	sample_shape: number[];
}

export interface Manifest {
	model: string;
	title?: string;
	inputs: TensorInfo[];
	outputs: TensorInfo[];
	default_layer_weights: number[][];
	structure: Structure;
	chunks: string[];
	onnx_bytes: number;
	onnx_sha256: string;
}

export type DatasetGroup = 'real' | 'synthetic' | 'imported' | 'created';

export interface Dataset {
	name: string;
	title: string;
	description: string;
	group: DatasetGroup;
	/** classification: labels are class indices; regression: labels are the targets, class_names is [] */
	task: Task;
	/** the label rule of a synthetic dataset, e.g. "y = x1 + x2 > 0" */
	formula: string | null;
	/** the spec file it was drawn from (datasets/<name>.json) */
	spec: Record<string, unknown>;
	feature_names: string[];
	class_names: string[];
	train_size: number;
	/** pre-drawn row subsets; "Resample" steps through them */
	samples: Sample[];
}

export interface Sample {
	seed: number;
	/** NaN = missing (null in the JSON file) */
	rows: number[][];
	labels: number[];
}

export interface DatasetEntry {
	name: string;
	title: string;
	group: DatasetGroup;
	task: Task;
}

export interface ModelEntry {
	name: string;
	title: string;
	/** absent in an older index.json = classification */
	task?: Task;
	/** one line: what the model is (the guided tour) */
	summary?: string;
	/** sources and licenses (tfm_viz/credits.py); the license files sit next to the model's chunks */
	credits?: Credits;
}

export interface CreditSource {
	label: string;
	url: string;
	/** SPDX identifier */
	license: string;
}

export interface Credits {
	copyright: string;
	code: CreditSource;
	weights: CreditSource;
	/** LICENSE, NOTICE and WEIGHTS_LICENSE where present */
	files: string[];
}

export interface Index {
	/** the first opens unless the URL names another (?model=) */
	models: ModelEntry[];
	datasets: DatasetEntry[];
}

export type TensorType = 'float32' | 'int64' | 'bool';
export type TensorArray = Float32Array | BigInt64Array | Uint8Array;

/** A tensor as it crosses the worker boundary (bool tensors are Uint8Array) */
export interface TensorData {
	type: TensorType;
	dims: number[];
	data: TensorArray;
}

export type Tensors = Record<string, TensorData>;
