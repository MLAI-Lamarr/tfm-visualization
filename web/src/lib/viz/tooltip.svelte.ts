/** One shared hover tooltip (rendered once by Tooltip.svelte). */
class TooltipState {
	visible = $state(false);
	x = $state(0);
	y = $state(0);
	lines = $state.raw<string[]>([]);
	/** a LaTeX formula typeset below the lines, or '' */
	tex = $state('');

	show(event: PointerEvent | MouseEvent, lines: string[], tex = '') {
		this.x = event.clientX;
		this.y = event.clientY;
		this.lines = lines;
		this.tex = tex;
		this.visible = true;
	}

	hide() {
		this.visible = false;
	}
}

export const tooltip = new TooltipState();
