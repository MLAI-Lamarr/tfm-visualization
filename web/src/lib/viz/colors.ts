/**
 * Color scales for the renderers (the dataviz reference palette). Sequential = one hue, light to
 * dark (anchor flipped in dark mode); diverging = blue / red arms with a gray midpoint;
 * categorical = classes in fixed slot order. Scales are 256-entry lookup tables interpolated
 * in OKLab.
 */
type RGB = [number, number, number];

export const CATEGORICAL = {
	light: ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948'],
	dark: ['#3987e5', '#d95926', '#199e70', '#c98500', '#d55181', '#008300', '#9085e9', '#e66767']
};
/** Classes past the 8 slots share this gray instead of cycling hues. */
const OTHER = { light: '#898781', dark: '#898781' };

const SEQUENTIAL = {
	light: ['#f3f8fe', '#cde2fb', '#9ec5f4', '#6da7ec', '#3987e5', '#256abf', '#184f95', '#0d366b'],
	dark: ['#1e1e21', '#0d366b', '#184f95', '#256abf', '#3987e5', '#6da7ec', '#9ec5f4', '#cde2fb']
};
const DIVERGING = {
	light: ['#1c5cab', '#3987e5', '#9ec5f4', '#f0efec', '#f4aaa9', '#e34948', '#a8282a'],
	dark: ['#6da7ec', '#3987e5', '#184f95', '#383835', '#8f2f30', '#e66767', '#f4aaa9']
};

export type ScaleKind = 'sequential' | 'diverging';

const mode = (dark: boolean) => (dark ? 'dark' : 'light');

export function classColor(k: number, dark: boolean): string {
	return CATEGORICAL[mode(dark)][k] ?? OTHER[mode(dark)];
}

function hexToRgb(hex: string): RGB {
	const n = parseInt(hex.slice(1), 16);
	return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

const toLinear = (c: number) => ((c /= 255) <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4);
const fromLinear = (c: number) =>
	Math.round(255 * Math.min(1, Math.max(0, c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055)));

function rgbToOklab([r, g, b]: RGB): RGB {
	[r, g, b] = [toLinear(r), toLinear(g), toLinear(b)];
	const l = Math.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b);
	const m = Math.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b);
	const s = Math.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b);
	return [
		0.2104542553 * l + 0.793617785 * m - 0.0040720468 * s,
		1.9779984951 * l - 2.428592205 * m + 0.4505937099 * s,
		0.0259040371 * l + 0.7827717662 * m - 0.808675766 * s
	];
}

function oklabToRgb([L, a, b]: RGB): RGB {
	const l = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3;
	const m = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3;
	const s = (L - 0.0894841775 * a - 1.291485548 * b) ** 3;
	return [
		fromLinear(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s),
		fromLinear(-1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s),
		fromLinear(-0.0041960863 * l - 0.7034186147 * m + 1.707614701 * s)
	];
}

function lut(stops: string[]): Uint8ClampedArray {
	const labs = stops.map((s) => rgbToOklab(hexToRgb(s)));
	const out = new Uint8ClampedArray(256 * 3);
	for (let i = 0; i < 256; i++) {
		const t = (i / 255) * (labs.length - 1);
		const j = Math.min(Math.floor(t), labs.length - 2);
		const f = t - j;
		const lab = labs[j].map((v, d) => v + f * (labs[j + 1][d] - v)) as RGB;
		out.set(oklabToRgb(lab), i * 3);
	}
	return out;
}

const LUTS = {
	sequential: { light: lut(SEQUENTIAL.light), dark: lut(SEQUENTIAL.dark) },
	diverging: { light: lut(DIVERGING.light), dark: lut(DIVERGING.dark) }
};

/** Maps values to LUT colors. Sequential covers [0, domain]; diverging covers [-domain, domain]. */
export function scale(kind: ScaleKind, domain: number, dark: boolean) {
	const table = LUTS[kind][mode(dark)];
	const d = domain || 1;
	return (value: number, out: Uint8ClampedArray, offset: number) => {
		const t = kind === 'sequential' ? value / d : (value / d + 1) / 2;
		const i = Number.isNaN(t) ? 0 : Math.round(255 * Math.min(1, Math.max(0, t))) * 3;
		out[offset] = table[i];
		out[offset + 1] = table[i + 1];
		out[offset + 2] = table[i + 2];
		out[offset + 3] = 255;
	};
}

/** CSS gradient for a legend bar */
export function gradient(kind: ScaleKind, dark: boolean): string {
	const stops = (kind === 'sequential' ? SEQUENTIAL : DIVERGING)[mode(dark)];
	return `linear-gradient(to right, ${stops.join(', ')})`;
}

/** The CSS color at position t ∈ [0, 1] of a scale (NaN = the lowest) */
export function scaleColor(kind: ScaleKind, t: number, dark: boolean): string {
	const table = LUTS[kind][mode(dark)];
	const i = Number.isNaN(t) ? 0 : Math.round(255 * Math.min(1, Math.max(0, t))) * 3;
	return `rgb(${table[i]}, ${table[i + 1]}, ${table[i + 2]})`;
}
