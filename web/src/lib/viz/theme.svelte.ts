/** Reactive light/dark flag for canvas drawing (CSS follows prefers-color-scheme on its own). */
class Theme {
	dark = $state(false);

	constructor() {
		if (typeof matchMedia === 'undefined') return;
		const media = matchMedia('(prefers-color-scheme: dark)');
		this.dark = media.matches;
		media.addEventListener('change', (e) => (this.dark = e.matches));
	}
}

export const theme = new Theme();
