/**
 * Packs the UI's input values into the graph's input tensors, following the input bindings of
 * the manifest's structure. Only packing: every computation happens inside the graph.
 */
import type { InputBinding, Manifest, TensorData, Tensors } from '#lib/types.ts';

export interface InputValues {
	features: number[][]; // rows x features, NaN = missing
	labels: number[]; // class index per row, -1 = unknown; regression: the target per row, NaN = unknown
	trainSize: number;
	numClasses: number;
}

function bound(binding: InputBinding, manifest: Manifest, input: InputValues): TensorData {
	const rows = input.features.length;
	switch (binding) {
		case 'features':
			return {
				type: 'float32',
				dims: [rows, 1, input.features[0]?.length ?? 0],
				data: Float32Array.from(input.features.flat())
			};
		case 'labels':
		case 'targets':
			return { type: 'float32', dims: [rows, 1], data: Float32Array.from(input.labels) };
		case 'train_size':
			return { type: 'int64', dims: [], data: BigInt64Array.of(BigInt(input.trainSize)) };
		case 'num_classes':
			return { type: 'int64', dims: [], data: BigInt64Array.of(BigInt(input.numClasses)) };
		case 'default_layer_weights': {
			const w = manifest.default_layer_weights;
			return { type: 'float32', dims: [w.length, w[0].length], data: Float32Array.from(w.flat()) };
		}
	}
}

export function buildFeeds(manifest: Manifest, input: InputValues): Tensors {
	return Object.fromEntries(
		Object.entries(manifest.structure.inputs).map(([name, binding]) => [name, bound(binding, manifest, input)])
	);
}
