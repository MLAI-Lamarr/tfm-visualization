/**
 * Colors and axes for regression targets (display only): one sequential scale over the sample's
 * targets, shared by the input table, the prediction column, the logit lens and the row dialog,
 * so a value has the same color everywhere.
 */
import { scaleColor } from '#lib/viz/colors.ts';

export interface TargetScale {
	/** the sample's smallest and largest target (padded when they are equal) */
	lo: number;
	hi: number;
	/** position of a value in [lo, hi] (clamped by the color, not here) */
	t: (v: number) => number;
	color: (v: number, dark: boolean) => string;
}

/** The scale over `values` (NaN ignored) */
export function targetScale(values: readonly number[]): TargetScale {
	const finite = values.filter((v) => Number.isFinite(v));
	let lo = finite.length ? Math.min(...finite) : 0;
	let hi = finite.length ? Math.max(...finite) : 1;
	if (hi - lo < 1e-12) [lo, hi] = [lo - 0.5, hi + 0.5];
	const t = (v: number) => (v - lo) / (hi - lo);
	return { lo, hi, t, color: (v, dark) => scaleColor('sequential', t(v), dark) };
}

const compact = new Intl.NumberFormat('en-US', { maximumSignificantDigits: 4, useGrouping: false });

/** A target or prediction for display: 4 significant digits, "–" for NaN */
export const formatTarget = (v: number) => (Number.isNaN(v) ? '–' : compact.format(v));

/** R² for display: two decimals, "–" without labelled test rows */
export const formatR2 = (v: number) => (Number.isNaN(v) ? '–' : v.toFixed(2));

/** "Nice" axis ticks covering [lo, hi]: 3 to 6 round values */
export function ticks(lo: number, hi: number, count = 4): number[] {
	const span = hi - lo || 1;
	const raw = span / count;
	const power = 10 ** Math.floor(Math.log10(raw));
	const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => span / s <= count + 1) ?? 10 * power;
	const out: number[] = [];
	for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) out.push(Number(v.toPrecision(12)));
	return out;
}
