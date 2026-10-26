/** Reading values out of output tensors (row-major). */
import type { TensorData } from '#lib/types.ts';

export function at(t: TensorData, ...index: number[]): number {
	let flat = 0;
	for (let i = 0; i < t.dims.length; i++) flat = flat * t.dims[i] + index[i];
	return Number(t.data[flat]);
}

export const fill = (template: string, layer: number) => template.replaceAll('{layer}', String(layer));

/** A 2-D slice of a tensor: get(r, c) for r < rows, c < cols. */
export interface MatrixView {
	rows: number;
	cols: number;
	get(r: number, c: number): number;
}

/** (rows, batch, dim) -> rows x dim of one batch member */
export function rowMatrix(t: TensorData, batch = 0): MatrixView {
	const [rows, batches, cols] = t.dims;
	return { rows, cols, get: (r, c) => Number(t.data[(r * batches + batch) * cols + c]) };
}

/** (batch, heads, rows, dim) -> rows x dim of one head */
export function headMatrix(t: TensorData, head: number, batch = 0): MatrixView {
	const [, heads, rows, cols] = t.dims;
	const base = (batch * heads + head) * rows * cols;
	return { rows, cols, get: (r, c) => Number(t.data[base + r * cols + c]) };
}

/** (batch, features) -> 1 x features */
export function batchRow(t: TensorData, batch = 0): MatrixView {
	const cols = t.dims[1];
	return { rows: 1, cols, get: (_r, c) => Number(t.data[batch * cols + c]) };
}
