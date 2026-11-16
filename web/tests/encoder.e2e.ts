/**
 * The encoder of a model with one token per feature group (Kumo Tabular; run scripts/publish_web.py
 * first): every cell side by side under its header, selecting cells and tokens (headers, the input
 * table, dialog pagers), the columns that stay and the steps folded into them, and the row dialog
 * of a cell stage.
 */
import { expect, test, type Page } from '@playwright/test';

const upToDate = (page: Page) => expect(page.getByTestId('status')).toHaveText(/Up to date/, { timeout: 240_000 });
const encoder = (page: Page) => page.locator('[data-section="encoder"]');
const stage = (page: Page, id: string) => encoder(page).locator(`[data-stage="${id}"]`);

test('shows every cell side by side, selects cells and tokens and shows the encoder attention', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
	await page.goto('/?model=kumo_tabular'); // iris: 4 features, 4 cells
	await upToDate(page);

	// cells, column attention, tokens, token attention, output; the steps in between fold into the next column
	await expect(encoder(page).locator('[data-stage]')).toHaveCount(5);
	for (const id of ['cells_in', 'col_attention', 'tokens', 'row_probs', 'row_output']) {
		await expect(stage(page, id)).toBeVisible();
	}
	// every cell side by side, the tokens after the 4 readout tokens; a header per cell
	await expect(stage(page, 'cells_in').locator('[data-sub]')).toHaveCount(4);
	await expect(stage(page, 'tokens').locator('[data-sub]')).toHaveCount(8);
	await expect(stage(page, 'tokens').getByRole('button', { name: /^Select / })).toHaveText(
		['CLS 1', 'CLS 2', 'CLS 3', 'CLS 4', 'x₁x₂x₄', 'x₂x₃x₁', 'x₃x₄x₂', 'x₄x₁x₃']
	);

	// a cell groups features c, c+1 and c+3 (circular); its header selects it and its token
	const cell = encoder(page).getByTestId('cell');
	const token = encoder(page).getByTestId('token');
	await expect(cell).toHaveText('Cell 1 · sepal length (cm), sepal width (cm), petal width (cm)');
	await stage(page, 'cells_in').getByRole('button', { name: 'Select Cell 2 · sepal width (cm), petal length (cm), sepal length (cm)' }).click();
	await expect(cell).toHaveText('Cell 2 · sepal width (cm), petal length (cm), sepal length (cm)');
	await expect(token).toContainText('Cell 2'); // the token follows the cell
	await expect(stage(page, 'tokens').locator('.sub.selected')).toHaveAttribute('data-sub', '5');
	// a readout token keeps the cell
	await stage(page, 'tokens').getByRole('button', { name: 'Select CLS 4' }).click();
	await expect(token).toHaveText('CLS 4');
	await expect(cell).toContainText('Cell 2');
	await expect(stage(page, 'cells_in').locator('.sub.selected')).toHaveAttribute('data-sub', '1');

	// the column attention: the selected cell's rows × rows matrix, arrows from its cells and ribbons on
	const induced = stage(page, 'col_attention').getByTestId('induced-matrix');
	await expect(induced).toContainText('Column Attention · Cell 2');
	await expect(induced.locator('svg.key path.arrow')).not.toHaveCount(0);
	// the token attention: the pinned row's token × token matrix (first test row: 51)
	const tokenMatrix = stage(page, 'row_probs').getByTestId('token-matrix');
	await expect(tokenMatrix).toContainText('Token Attention · Row 51');
	await expect(tokenMatrix.locator('path.query')).toHaveCount(1);
	// a click on a column-attention row pins it; the token matrix follows
	const canvas = induced.locator('canvas');
	const box = (await canvas.boundingBox())!;
	await canvas.click({ position: { x: 20, y: box.height * (11.5 / 60) } }); // row 12
	await expect(tokenMatrix).toContainText('Token Attention · Row 12');
	// the row bands show left of a token column: a click there pins the row without opening the row dialog
	const gap = (await stage(page, 'tokens').getByTestId('band-gap').boundingBox())!;
	const row52 = (await page.locator('[data-band-row="51"]').boundingBox())!;
	await page.mouse.click(gap.x + gap.width / 2, row52.y + row52.height / 2);
	await expect(tokenMatrix).toContainText('Token Attention · Row 52');
	await expect(page.locator('[data-band-row="51"]')).toHaveClass(/pinned/);
	await expect(page.getByTestId('row-dialog')).toBeHidden();
	// a click on a token matrix row selects that query token (here the sixth: Cell 2), the headers follow
	const tokenCanvas = tokenMatrix.locator('canvas');
	const tbox = (await tokenCanvas.boundingBox())!;
	const queries = Math.round(tbox.height / 22);
	await tokenCanvas.click({ position: { x: 5, y: tbox.height * (5.5 / queries) } });
	await expect(stage(page, 'tokens').locator('.sub.selected')).toHaveAttribute('data-sub', '5');
	await expect(stage(page, 'tokens').getByRole('button', { name: /^Select Cell 2/ })).toHaveAttribute('aria-pressed', 'true');

	// a click on a feature's header shows the cell that starts with it
	await page.getByTitle('Show all 4 features').click();
	await page.getByRole('button', { name: 'Show the cell of petal width (cm)' }).click();
	await expect(cell).toHaveText('Cell 4 · petal width (cm), sepal length (cm), petal length (cm)');
	await expect(page.locator('th.in-cell')).toHaveCount(3);

	// the last row block updates only the readout tokens
	for (let i = 0; i < 3; i++) await encoder(page).getByRole('button', { name: 'Next layer' }).click();
	await expect(encoder(page).getByTestId('layer')).toHaveText('Layer 4 / 4');
	await expect(stage(page, 'row_output').locator('[data-sub]')).toHaveCount(4);
	// a cell is only a key there: the 4 × 8 matrix still stands, its key column framed, a note, no ribbon
	await expect(tokenMatrix.locator('canvas')).toBeVisible();
	await expect(tokenMatrix.getByTestId('token-matrix-note')).toContainText('Only CLS 1–4 are queries in this layer');
	await expect(tokenMatrix.locator('.key-column')).toBeVisible();
	await expect(tokenMatrix.locator('circle.query-dot')).toHaveCount(4);
	await expect(tokenMatrix.locator('path.ribbon')).toHaveCount(0);
	// a CLS token is a query: its row, its ribbon
	await stage(page, 'row_output').getByRole('button', { name: 'Select CLS 4' }).click();
	await expect(tokenMatrix.getByTestId('token-matrix-note')).toHaveCount(0);
	await expect(tokenMatrix.locator('path.ribbon')).toHaveCount(1);
	await expect(tokenMatrix.locator('circle.query-dot')).toHaveCount(1);

	// the token attention dialog: the matrix, the pinned row's bars and its token × token matrix, then the steps
	await stage(page, 'row_probs').locator('.title').click();
	const dialog = page.locator('dialog[open]');
	await expect(dialog.locator('h2')).toHaveText('Compression layer 4 · Token attention');
	await expect(dialog).toContainText('every query token (rows) over every token (columns)');
	await expect(dialog).toContainText('How it is computed');
	await expect(dialog.locator('[data-step="q_gate"]')).toBeVisible();
	await page.keyboard.press('Escape');

	// the column attention: the two induced maps fold into it, with a cell pager
	await stage(page, 'col_attention').locator('.title').click();
	await expect(dialog.locator('h2')).toHaveText('Compression layer 4 · Column attention');
	await expect(dialog.getByTestId('folded').locator('[data-step]')).toHaveCount(2); // inducing, col_probs (the matrix itself stands above)
	await expect(dialog).toContainText('mean over heads');
	await dialog.getByRole('button', { name: 'Previous cell' }).click();
	await expect(dialog.getByTestId('dialog-cell')).toContainText('Cell 3');
	await page.keyboard.press('Escape');
	await expect(cell).toContainText('Cell 3');

	// the tokens column stands for the column block's attention output, residual, MLP and output
	await stage(page, 'tokens').locator('.title').click();
	await expect(dialog.getByTestId('folded').locator('[data-step]')).toHaveCount(5);
	await expect(dialog.locator('[data-step="col_residual"]')).toBeVisible();
	await page.keyboard.press('Escape');

	// a click on a cell's strip selects that cell and opens the row dialog
	await stage(page, 'cells_in').locator('[data-sub="1"] canvas').first().click({ position: { x: 4, y: 4 } });
	const rowDialog = page.getByTestId('row-dialog');
	await expect(rowDialog.locator('h2')).toHaveText('Compression layer 4 · Cells');
	await page.keyboard.press('Escape');
	await expect(cell).toContainText('Cell 2');
	expect(errors).toEqual([]);
});
