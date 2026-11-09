/**
 * The encoder of a model with one token per feature group (Kumo Tabular; run scripts/publish_web.py
 * first): the cell and token pagers, picking a cell from the input table, the token and induced
 * attention, their dialogs, and the row dialog of a cell stage.
 */
import { expect, test, type Page } from '@playwright/test';

const upToDate = (page: Page) => expect(page.getByTestId('status')).toHaveText(/Up to date/, { timeout: 240_000 });
const encoder = (page: Page) => page.locator('[data-section="encoder"]');
const stage = (page: Page, id: string) => encoder(page).locator(`[data-stage="${id}"]`);

test('pages cells and tokens and shows the encoder attention', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
	await page.goto('/?model=kumo_tabular'); // iris: 4 features, 4 cells
	await upToDate(page);

	// a cell groups features c, c+1 and c+3 (circular)
	const cell = encoder(page).getByTestId('cell');
	const token = encoder(page).getByTestId('token');
	await expect(cell).toHaveText('Cell 1 / 4 · sepal length (cm), sepal width (cm), petal width (cm)');
	await expect(token).toHaveText('Cell 1 · sepal length (cm), sepal width (cm), petal width (cm)');
	await encoder(page).getByRole('button', { name: 'Next cell' }).click();
	await expect(cell).toHaveText('Cell 2 / 4 · sepal width (cm), petal length (cm), sepal length (cm)');
	await expect(token).toContainText('Cell 2'); // the token follows the cell
	// the readout tokens come before the cells
	await encoder(page).getByRole('button', { name: 'Previous token' }).click();
	await encoder(page).getByRole('button', { name: 'Previous token' }).click();
	await expect(token).toHaveText('Readout 4');
	await expect(cell).toContainText('Cell 1 / 4'); // stepping back passed cell 1's token; a readout token keeps it

	// a click on a feature's header shows the cell that starts with it
	await page.getByTitle('Show all 4 features').click();
	await page.getByRole('button', { name: 'Show the cell of petal width (cm)' }).click();
	await expect(cell).toHaveText('Cell 4 / 4 · petal width (cm), sepal length (cm), petal length (cm)');
	await expect(page.locator('th.in-cell')).toHaveCount(3);

	// every encoder column is drawn; the induced attention: rows × 128 inducing points
	await expect(stage(page, 'inducing').locator('canvas').first()).toBeVisible();
	await expect(stage(page, 'col_probs').locator('canvas').first()).toBeVisible();
	await expect(stage(page, 'row_probs').locator('canvas').first()).toBeVisible();

	// the last row block updates only the readout tokens
	for (let i = 0; i < 3; i++) await encoder(page).getByRole('button', { name: 'Next layer' }).click();
	await expect(encoder(page).getByTestId('layer')).toHaveText('Layer 4 / 4');
	await expect(stage(page, 'row_probs')).toContainText('readouts only');
	await encoder(page).getByRole('button', { name: 'Previous token' }).click(); // cell 3 …
	for (let i = 0; i < 3; i++) await encoder(page).getByRole('button', { name: 'Previous token' }).click();
	await expect(token).toHaveText('Readout 4');
	await expect(stage(page, 'row_probs').locator('canvas').first()).toBeVisible();

	// the token attention dialog: the matrix, the pinned row's bars and its token × token matrix, then the steps
	await stage(page, 'row_probs').locator('.title').click();
	const dialog = page.locator('dialog[open]');
	await expect(dialog.locator('h2')).toHaveText('Encoder layer 4 · Token attention');
	await expect(dialog).toContainText('every query token (rows) over every token (columns)');
	await expect(dialog).toContainText('How it is computed');
	await expect(dialog.locator('[data-step="q_gate"]')).toBeVisible();
	await page.keyboard.press('Escape');

	// the inducing step: its updated points are in the dialog
	await stage(page, 'inducing').locator('.title').click();
	await expect(dialog.locator('h2')).toHaveText('Encoder layer 4 · Inducing points ← rows');
	await expect(dialog.locator('[data-step="induced"]')).toContainText('128 inducing points × 128 dimensions');
	await page.keyboard.press('Escape');

	// a cell stage's strip opens the row dialog with its inputs: the residual and the attention output
	await stage(page, 'col_residual').locator('canvas').first().click({ position: { x: 4, y: 4 } });
	const rowDialog = page.getByTestId('row-dialog');
	await expect(rowDialog.locator('h2')).toHaveText('Encoder layer 4 · Add');
	await expect(rowDialog).toContainText('Attention output');
	expect(errors).toEqual([]);
});
