/**
 * The formula creator's feature distributions: a feature is either one random draw with number
 * parameters (picked from a dropdown) or a free formula. A distribution is stored as its
 * expression (`uniform(-1, 1)`), so specs keep one format; `readDistribution` recognizes one again.
 */

export type DistributionKind = 'uniform' | 'integer' | 'normal';
export type FeatureKind = DistributionKind | 'formula';

export interface Distribution {
	kind: DistributionKind;
	a: number;
	b: number;
}

export const DISTRIBUTIONS: Record<
	DistributionKind,
	{ label: string; help: string; params: [string, string]; defaults: [number, number] }
> = {
	uniform: { label: 'Uniform', help: 'decimal numbers, evenly spread from … to', params: ['from', 'to'], defaults: [-1, 1] },
	integer: { label: 'Integer', help: 'whole numbers from … to, each equally likely', params: ['from', 'to'], defaults: [1, 3] },
	normal: { label: 'Normal', help: 'a bell curve around the mean', params: ['mean', 'sd'], defaults: [0, 1] }
};

export const isDistribution = (kind: FeatureKind): kind is DistributionKind => kind !== 'formula';

const NUMBER = String.raw`(-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)`;
const CALL = new RegExp(String.raw`^\s*(uniform|integer|normal)\s*\(\s*${NUMBER}\s*,\s*${NUMBER}\s*\)\s*$`);

/** The distribution an expression is, if it is exactly one draw with number parameters */
export function readDistribution(value: string): Distribution | null {
	const match = CALL.exec(value);
	return match ? { kind: match[1] as DistributionKind, a: Number(match[2]), b: Number(match[3]) } : null;
}

export const distributionValue = ({ kind, a, b }: Distribution) => `${kind}(${a}, ${b})`;

/** Why these parameters are invalid ('' = valid); a and b are null while a field is empty */
export function distributionError(kind: DistributionKind, a: number | null, b: number | null): string {
	const [p, q] = DISTRIBUTIONS[kind].params;
	if (!Number.isFinite(a) || !Number.isFinite(b) || a === null || b === null) return `enter a number for ${p} and ${q}`;
	if (kind === 'normal') return b >= 0 ? '' : 'sd must be ≥ 0';
	if (kind === 'integer' && !(Number.isInteger(a) && Number.isInteger(b))) return 'from and to must be whole numbers';
	return a <= b ? '' : 'from must be ≤ to';
}
