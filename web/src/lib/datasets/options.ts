/**
 * The sampling options both dataset dialogs offer (components/SpecOptions.svelte), as edited:
 * '' = the spec's default. `optionsSpec` turns them into spec keys, `specOptions` reads them back.
 */
import type { SpecOptions } from '#lib/datasets/spec.ts';

export interface OptionValues {
	rows: number | '';
	trainSize: number | '';
	samples: number | '';
	seed: number | '';
	balanced: boolean;
	labelNoise: number;
	missing: number;
}

export const defaultOptions = (): OptionValues => ({
	rows: '',
	trainSize: '',
	samples: '',
	seed: '',
	balanced: false,
	labelNoise: 0,
	missing: 0
});

/** Only what differs from the defaults, as spec keys */
export function optionsSpec(o: OptionValues): Omit<SpecOptions, 'title'> {
	const spec: Omit<SpecOptions, 'title'> = {};
	if (o.rows !== '') spec.rows = o.rows;
	if (o.trainSize !== '') spec.train_size = o.trainSize;
	if (o.samples !== '') spec.samples = o.samples;
	if (o.seed !== '') spec.seed = o.seed;
	if (o.balanced) spec.balanced = true;
	if (o.labelNoise > 0) spec.label_noise = o.labelNoise;
	if (o.missing > 0) spec.missing = o.missing;
	return spec;
}

export const specOptions = (spec: SpecOptions): OptionValues => ({
	rows: spec.rows ?? '',
	trainSize: spec.train_size ?? '',
	samples: spec.samples ?? '',
	seed: spec.seed ?? '',
	balanced: spec.balanced ?? false,
	labelNoise: spec.label_noise ?? 0,
	missing: spec.missing ?? 0
});
