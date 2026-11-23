/**
 * Regression in the dataset dialogs and the plot (run scripts/publish_web.py first): the plot's ŷ
 * heatmap (two or more features) and curve with its 10–90% band (one feature); Import CSV and the
 * formula creator under the regression task (a numeric target, no classes, the task's templates).
 */
import { expect, test, type Page } from '@playwright/test';
import { fileURLToPath } from 'node:url';

const PENGUINS = fileURLToPath(new URL('../../datasets/penguins.csv', import.meta.url));
const upToDate = (page: Page) => expect(page.getByTestId('status')).toHaveText(/Up to date/, { timeout: 240_000 });

function collectErrors(page: Page) {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
	return errors;
}

test('the plot shows ŷ over two features, and a curve with its band for one feature', async ({ page }) => {
	const errors = collectErrors(page);
	await page.goto('/?task=regression');
	await upToDate(page);

	await page.getByTestId('plot').click();
	const dialog = page.getByTestId('plot-dialog');
	await expect(dialog.locator('h2')).toHaveText('Dataset and predictions');
	await expect(dialog.getByTestId('point')).toHaveCount(60);
	const regions = dialog.getByTestId('regions');
	await expect(regions).toHaveAttribute('data-done', '12', { timeout: 120_000 });
	const painted = await regions.evaluate((canvas: HTMLCanvasElement) => {
		const data = canvas.getContext('2d')!.getImageData(0, 0, canvas.width, canvas.height).data;
		let n = 0;
		for (let i = 3; i < data.length; i += 4) if (data[i] > 0) n++;
		return n;
	});
	expect(painted).toBe(48 * 48);
	await expect(dialog.getByTestId('plot-caption')).toContainText(/Final prediction · test R² -?\d\.\d\d · RMSE/);
	await expect(dialog.getByTestId('plot-slice')).toContainText('train medians');
	// a lens recomputes the background
	await dialog.getByRole('button', { name: 'L3', exact: true }).click();
	await expect(dialog.getByTestId('plot-caption')).toContainText("Layer 3's lens");
	await expect(regions).toHaveAttribute('data-done', '12', { timeout: 120_000 });
	await page.keyboard.press('Escape');

	// one feature: the feature against the target, the curve and its band along it
	await page.getByTestId('dataset').selectOption('sine');
	await upToDate(page);
	await page.getByTestId('plot').click();
	await expect(dialog.getByTestId('plot-curve')).toHaveAttribute('data-done', '1', { timeout: 120_000 });
	const curvePoints = await dialog.getByTestId('plot-curve').getAttribute('points');
	expect(curvePoints!.trim().split(' ')).toHaveLength(192);
	await expect(dialog.getByTestId('plot-band')).toHaveAttribute('points', /\d/);
	await expect(dialog.getByTestId('plot-x')).toHaveCount(0);
	expect(errors).toEqual([]);
});

test('Import CSV under regression: a numeric target, text targets rejected', async ({ page }) => {
	const errors = collectErrors(page);
	await page.goto('/?task=regression');
	await upToDate(page);
	await page.getByRole('button', { name: 'Import CSV' }).click();
	const dialog = page.getByTestId('import-dialog');
	await expect(dialog.locator('h2')).toHaveText('Import CSV · regression');
	await dialog.locator('input[type="file"]').setInputFiles(PENGUINS);
	// feature columns are checked first: without the text columns, a text target is the problem
	await dialog.getByRole('button', { name: 'Exclude text columns' }).click();
	await dialog.getByLabel('Target').selectOption('species');
	await expect(dialog.getByTestId('import-error')).toContainText("the target 'species', row 1: 'Adelie' is not a number");
	await dialog.getByLabel('Target').selectOption('body_mass_g');
	await dialog.getByRole('button', { name: 'Exclude text columns' }).click();
	await expect(dialog.getByTestId('import-error')).toHaveCount(0);
	await expect(dialog.getByTestId('import-summary')).toContainText('4 features · numeric target (');
	await expect(dialog.getByText('Balanced classes')).toHaveCount(0);
	await dialog.getByLabel('Title').fill('Penguin mass');
	await dialog.getByRole('button', { name: 'Import', exact: true }).click();
	await expect(dialog).toBeHidden();

	await expect(page.getByTestId('dataset').locator('optgroup[label="Imported"] option')).toHaveText(['Penguin mass']);
	await upToDate(page);
	await expect(page.locator('tbody tr.test td.pred').first()).toHaveText(/^\s*\d+(\.\d+)?\s*$/);
	// a classification task does not list it
	await page.getByTestId('task').selectOption('classification');
	await upToDate(page);
	await expect(page.getByTestId('dataset').locator('option', { hasText: 'Penguin mass' })).toHaveCount(0);
	expect(errors).toEqual([]);
});

test('the formula creator under regression: the task’s templates, a numeric label, no classes', async ({ page }) => {
	const errors = collectErrors(page);
	await page.goto('/?task=regression');
	await upToDate(page);
	await page.getByRole('button', { name: 'New dataset' }).click();
	const dialog = page.getByTestId('formula-dialog');
	await expect(dialog.locator('h2')).toHaveText('New dataset · regression');
	const templates = dialog.getByRole('group', { name: 'Start from' });
	await expect(templates.locator('.card-title')).toHaveText(['Linear: 2 x1 − x2 + noise', 'Sine: sin(2x) + noise', 'Empty']);
	await expect(dialog.getByLabel('Label', { exact: true })).toHaveValue('2 * x1 - x2 + normal(0, 0.1)');
	await expect(dialog.getByTestId('formula-summary')).toHaveText('✓ 2 features · numeric target · 60 rows (50 train)');
	await expect(dialog.getByTestId('target-range')).toBeVisible();
	await expect(dialog.getByLabel('Class 0 name')).toHaveCount(0);

	await dialog.getByLabel('Label', { exact: true }).fill('x1 * x2');
	await dialog.getByLabel('Title').fill('Product');
	await dialog.getByRole('button', { name: 'Create' }).click();
	await expect(dialog).toBeHidden();
	await expect(page.getByTestId('dataset').locator('optgroup[label="Created"] option')).toHaveText(['Product']);
	await upToDate(page);
	await expect(page.locator('tbody tr.test td.pred').first()).toHaveText(/^\s*-?\d/);
	expect(errors).toEqual([]);
});
