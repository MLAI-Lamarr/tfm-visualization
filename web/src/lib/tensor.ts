/** Reading values out of output tensors (row-major). */
import type { TensorData } from '#lib/types.ts';

export function at(t: TensorData, ...index: number[]): number {
	let flat = 0;
	for (let i = 0; i < t.dims.length; i++) flat = flat * t.dims[i] + index[i];
	return Number(t.data[flat]);
}

export const fill = (template: string, layer: number) => template.replaceAll('{layer}', String(layer));
