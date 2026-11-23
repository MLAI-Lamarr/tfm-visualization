/**
 * The task picker and TabICLv2's classifier (run scripts/publish_web.py first): the picker lists the
 * tasks the published models predict and the model dropdown only that task's models; TabICLv2 has two
 * per-layer sections in its Compression Module (columns, then rows), each with its own pager, cells of
 * features (c+1, c+2, c+4) and the QASSMax steps in its query breakdown.
 */
import { expect, test, type Page } from '@playwright/test';

const upToDate = (page: Page) => expect(page.getByTestId('status')).toHaveText(/Up to date/, { timeout: 240_000 });
const section = (page: Page, id: string) => page.locator(`[data-section="${id}"]`);
const options = (page: Page, testId: string) => page.getByTestId(testId).locator('option');

test('the task picker filters the models; ?model= alone implies its task', async ({ page }) => {
	await page.goto('/');
	await upToDate(page);
	await expect(page.getByTestId('task')).toHaveValue('classification');
	await expect(options(page, 'task')).toHaveText(['Classification', 'Regression']);
	await expect(options(page, 'model')).toHaveText(['TabPFN v1', 'Kumo Tabular (small)', 'TabICLv2']);
	await expect(page.getByTestId('model').locator('option[value="tabicl_v2_regressor"]')).toHaveCount(0);
	// the dataset dropdown lists the task's datasets only
	await expect(page.getByTestId('dataset').locator('option[value="iris"]')).toHaveCount(1);
	await expect(page.getByTestId('dataset').locator('option[value="diabetes"]')).toHaveCount(0);

	await page.goto('/?model=tabicl_v2_classifier');
	await upToDate(page);
	await expect(page.getByTestId('task')).toHaveValue('classification');
	await expect(page.getByTestId('model')).toHaveValue('tabicl_v2_classifier');
	await expect(page.getByTestId('dataset')).toHaveValue('iris');
});

test('TabICLv2 classifier: column and row sections, cells, QASSMax breakdown', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));

	await page.goto('/?model=tabicl_v2_classifier');
	await upToDate(page);
	// preprocessing, cell embedding, columns, rows, row embedding, ICL, prediction
	await expect(page.locator('[data-section]')).toHaveCount(7);
	await expect(page.locator('[data-module="compression"] [data-section]')).toHaveCount(3);
	const columns = section(page, 'columns');
	const rows = section(page, 'rows');
	await expect(columns.locator('h2')).toHaveText('Compression layer 1 · columns');
	await expect(rows.locator('h2')).toHaveText('Compression layer 1 · rows');

	// one pager per per-layer section
	await expect(columns.getByTestId('layer')).toHaveText('Layer 1 / 3');
	await expect(rows.getByTestId('layer')).toHaveText('Layer 1 / 3');
	await expect(section(page, 'layer').getByTestId('layer')).toHaveText('Layer 1 / 12');
	await columns.getByRole('button', { name: 'Next layer' }).click();
	await expect(columns.locator('h2')).toHaveText('Compression layer 2 · columns');
	await expect(rows.getByTestId('layer')).toHaveText('Layer 1 / 3');

	// cells group the features c+1, c+2, c+4 (circular over the 4 iris features); CLS tokens first in the rows
	await expect(rows.locator('[data-stage="tokens"]').getByRole('button', { name: /^Select / })).toHaveText(
		['CLS 1', 'CLS 2', 'CLS 3', 'CLS 4', 'x₂x₃x₁', 'x₃x₄x₂', 'x₄x₁x₃', 'x₁x₂x₄']
	);
	await expect(columns.getByTestId('cell')).toHaveText('Cell 1 · sepal width (cm), petal length (cm), sepal length (cm)');

	// the column attention dialog shows the inducing step it folds, named with the section and layer
	await columns.locator('[data-stage="col_attention"] .title').click();
	const dialog = page.getByRole('dialog');
	await expect(dialog.locator('h2')).toHaveText('Compression layer 2 · columns · Column attention');
	await expect(dialog).toContainText('Inducing points ← rows');
	await page.keyboard.press('Escape');

	// the ICL query's breakdown in the row dialog: norm, projection, length scale (a vector per head), modulation
	const band = (await page.locator('[data-band-row="50"]').boundingBox())!;
	const center = band.y + band.height / 2;
	const canvas = section(page, 'layer').locator('[data-col="qkv-scores"] canvas').first();
	await canvas.scrollIntoViewIfNeeded();
	const box = (await canvas.boundingBox())!;
	await page.mouse.click(box.x + box.width / 2, center - band.y + (await page.locator('[data-band-row="50"]').boundingBox())!.y);
	const rowDialog = page.getByTestId('row-dialog');
	await expect(rowDialog.locator('h2')).toHaveText('ICL layer 1 · Query / Key / Value');
	await expect(rowDialog).toContainText('Length scale');
	await expect(rowDialog).toContainText('Query modulation');
	await page.keyboard.press('Escape');
	expect(errors).toEqual([]);
});

test('regression: switching the task, numbers in the table, intervals, R² and the predicted distribution', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));

	await page.goto('/');
	await upToDate(page);
	await page.getByTestId('task').selectOption('regression');
	await expect(page).toHaveURL(/task=regression/);
	await upToDate(page);
	await expect(options(page, 'model')).toHaveText(['TabICLv2']);
	await expect(page.getByTestId('model')).toHaveValue('tabicl_v2_regressor');
	await expect(page.getByTestId('dataset')).toHaveValue('diabetes');
	await expect(page.getByTestId('plot')).toBeDisabled();

	// y and ŷ are numbers; train rows have no ŷ
	const testRow = page.locator('tbody tr.test').first();
	await expect(testRow.locator('td.pred')).toHaveText(/^\s*-?\d+(\.\d+)?\s*$/);
	await expect(testRow.locator('td.pred')).toHaveAttribute('title', /10–90% interval \[/);

	// the prediction column draws an interval per test row; the lens footer is R²
	const final = section(page, 'final');
	await expect(final.locator('svg.row[data-row="50"] .band')).toHaveCount(1);
	await expect(final.locator('svg.row[data-row="0"] .train')).toHaveCount(0); // row 0 sits in the collapsed gap
	await expect(final.locator('[data-col="logit-lens"] .footer text')).toHaveText('R²');
	await expect(page.locator('.navigator .note')).toContainText('lens R²');

	// a click on the prediction opens the decoder readout: distribution, verdict, trajectory
	await final.locator('svg.row[data-row="50"]').click();
	const dialog = page.getByTestId('row-dialog');
	await expect(dialog.locator('h2')).toHaveText('Prediction · Prediction');
	await expect(dialog.getByTestId('distribution').locator('polyline')).toHaveCount(1);
	await expect(dialog.getByTestId('verdict')).toContainText('ŷ =');
	await expect(dialog.getByTestId('verdict')).toContainText('10–90%');
	await expect(dialog.getByTestId('trajectory').locator('circle.marker')).toHaveCount(13);
	await dialog.getByTestId('trajectory').locator('rect.hit').nth(4).click();
	await expect(dialog.locator('h2')).toHaveText('Logit lens · layer 5 lens');
	await page.keyboard.press('Escape');

	// the split keeps two rows on each side
	const handle = page.locator('[data-split-handle]');
	await expect(handle).toHaveAttribute('aria-valuemin', '2');
	await expect(handle).toHaveAttribute('aria-valuemax', '58');
	await handle.focus();
	for (let i = 0; i < 3; i++) await page.keyboard.press('PageDown');
	await expect(page.getByTestId('split')).toHaveText('58 train · 2 test');
	await upToDate(page);
	expect(errors).toEqual([]);
});
