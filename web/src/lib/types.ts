/**
 * Shapes of the files scripts/publish_web.py writes to static/data/. The manifest's `structure`
 * says what the graph computes (see tfm_viz/structure.py); how it is shown is decided here, in
 * renderers/index.ts (kind -> renderer) and view.ts (section role -> presentation).
 * tests/test_structure.py checks that Kind, Slot, SectionRole and InputBinding match the Python side.
 */

/** What an output tensor is (shape kinds) or how it was computed (operation kinds) */
export type Kind =
	| 'row_vectors' // (rows, batch, dim)
	| 'feature_mask' // (batch, features) bool
	| 'head_vectors' // (batch, heads, rows, dim)
	| 'class_probs' // (rows, batch, classes)
	| 'query' // (batch, heads, rows, dim)
	| 'key'
	| 'value'
	| 'attention_scores' // (batch, heads, rows, rows) {query, key}, before the softmax
	| 'attention_probs' // (batch, heads, rows, rows) {scores}, rows sum to 1
	| 'attention_context' // (batch, heads, rows, dim) {probs, value}
	| 'add_norm'; // (rows, batch, dim) {x, sublayer}; x is the residual
/** Input slots of the kinds: shape kinds and query / key / value take `from` */
export type Slot = 'from' | 'query' | 'key' | 'scores' | 'probs' | 'value' | 'x' | 'sublayer';
/** What a section of the forward pass does */
export type SectionRole = 'preprocessing' | 'embedding' | 'layer' | 'prediction';
/** What a graph input means, i.e. how the UI fills it */
export type InputBinding = 'features' | 'labels' | 'train_size' | 'num_classes' | 'default_layer_weights';

export interface Stage {
	id: string;
	title: string;
	/** ONNX output name; "{layer}" is replaced by the layer index in per-layer sections */
	output: string;
	kind: Kind;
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
	per_layer: boolean;
	stages: Stage[];
}

export interface Structure {
	inputs: Record<string, InputBinding>;
	limits: { max_features: number; max_classes: number };
	layers: { count: number; heads: number; accuracy: string; probs: string };
	final: { probs: string; pred: string; accuracy: string };
	sections: Section[];
}

export interface TensorInfo {
	name: string;
	dtype: string;
	sample_shape: number[];
}

export interface Manifest {
	model: string;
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
}

export interface Index {
	models: string[];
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
