/**
 * The formula creator (run scripts/publish_web.py first): distributions picked from the dropdown
 * (integer features compared with ==, "y =" typed into the label), then a dataset made from the XOR
 * template (invalid formulas and parameters rejected per field, a class renamed, a formula feature
 * added), run by the model, kept after a reload, edited and removed.
 */
import { expect, test, type Page } from '@playwright/test';

const status = (page: Page) => page.getByTestId('status');

async function waitForResult(page: Page, after = -1) {
	await expect(status(page)).toHaveText(/Up to date/, { timeout: 120_000 });
	const version = Number(await status(page).getAttribute('data-result-version'));
	expect(version).toBeGreaterThan(after);
	return version;
}

test('creates, edits and removes a dataset from formulas', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
	page.on('dialog', (d) => d.accept()); // the confirm() of Remove

	await page.goto('/');
	let version = await waitForResult(page);
	await page.getByRole('button', { name: 'New dataset' }).click();
	const dialog = page.getByTestId('formula-dialog');
	await expect(dialog).toBeVisible();
	// starts from the linear template
	await expect(dialog.getByLabel('Label', { exact: true })).toHaveValue('x1 + x2 > 0');
	await expect(dialog.getByTestId('scatter').locator('circle[stroke-width="2"]')).toHaveCount(60);

	// uniform features are never equal; integer ones are; the label may start with "y ="
	await expect(dialog.getByLabel('Feature 1 distribution')).toHaveValue('uniform');
	await dialog.getByLabel('Label', { exact: true }).fill('y=x1==x2');
	await expect(dialog.getByTestId('label-error')).toContainText('always 0');
	for (const n of [1, 2]) {
		await dialog.getByLabel(`Feature ${n} distribution`).selectOption('integer');
		await dialog.getByLabel(`Feature ${n} from`).fill('1');
		await dialog.getByLabel(`Feature ${n} to`).fill('3');
	}
	await expect(dialog.getByTestId('label-error')).toHaveCount(0);
	await expect(dialog.getByTestId('class-counts')).toContainText('true');
	await dialog.getByLabel('Feature 1 to').fill('0');
	await expect(dialog.getByTestId('feature-error')).toContainText('from must be ≤ to');

	const templates = dialog.getByRole('group', { name: 'Start from' });
	await templates.getByRole('button', { name: 'XOR', exact: true }).click();
	await expect(templates.getByRole('button', { name: 'XOR', exact: true })).toHaveAttribute('aria-pressed', 'true');
	await expect(dialog.getByLabel('Label', { exact: true })).toHaveValue('(x1 > 0) xor (x2 > 0)');
	await expect(dialog.getByLabel('Title')).toHaveValue('XOR (copy)');
	const create = dialog.getByRole('button', { name: 'Create' });
	await expect(dialog.getByTestId('formula-summary')).toHaveText(/2 features · 2 classes · 60 rows/);

	// errors per field, not passed on to the label; the preview keeps the last valid dataset, dimmed;
	// Create waits until every formula is valid
	await dialog.getByLabel('Feature 2 distribution').selectOption('formula');
	await expect(dialog.getByLabel('Feature 2 expression')).toHaveValue('uniform(-1, 1)');
	await dialog.getByLabel('Feature 2 expression').fill('x3 + 1');
	await expect(dialog.getByTestId('feature-error')).toContainText("unknown name 'x3'");
	await expect(dialog.getByTestId('label-error')).toHaveCount(0);
	await expect(dialog.getByTestId('preview-stale')).toBeVisible();
	await expect(dialog.getByTestId('formula-summary')).toHaveText('1 field needs a fix');
	await expect(create).toBeDisabled();
	// the insert bar writes at the caret and offers only the features above
	const expr2 = dialog.getByLabel('Feature 2 expression');
	await expr2.fill('');
	const bar = dialog.getByTestId('insert-bar');
	await expect(bar.getByRole('button', { name: 'x2', exact: true })).toHaveCount(0);
	await bar.getByRole('button', { name: 'uniform', exact: true }).click();
	await expect(expr2).toHaveValue('uniform(-1, 1)');
	await expect(expr2).toBeFocused();
	await expect(dialog.getByTestId('feature-error')).toHaveCount(0);
	await expect(dialog.getByTestId('preview-stale')).toHaveCount(0);
	await dialog.getByLabel('Label', { exact: true }).fill('x1 + x2');
	await expect(dialog.getByTestId('label-error')).toContainText('must be a class index');
	await expect(create).toBeDisabled();
	await dialog.getByLabel('Label', { exact: true }).fill('(x1 > 0) xor (x2 > 0)');
	await expect(dialog.getByTestId('label-error')).toHaveCount(0);

	// a third feature derived from the first two; a class renamed
	await dialog.getByRole('button', { name: 'Add feature' }).click();
	await dialog.getByLabel('Feature 3 distribution').selectOption('formula');
	await dialog.getByLabel('Feature 3 expression').fill('x1 * x2 + normal(0, 0.05)');
	await dialog.getByLabel('Class 1 name').fill('different');
	await expect(dialog.getByTestId('class-counts')).toContainText('different');
	await dialog.getByLabel('Title').fill('My XOR');
	await create.click();
	await expect(dialog).toBeHidden();

	const select = page.getByTestId('dataset');
	await expect(select.locator('optgroup[label="Created"] option')).toHaveText(['My XOR']);
	await expect(page.getByTestId('formula')).toHaveText('y = (x1 > 0) xor (x2 > 0)');
	version = await waitForResult(page, version);
	await expect(page.getByTestId('split')).toHaveText('50 train · 10 test');
	await expect(page.locator('td.pred').filter({ hasText: /\w/ })).toHaveCount(10);

	// kept in this browser
	await page.reload();
	await waitForResult(page);
	await select.selectOption({ label: 'My XOR' });
	await expect(page.getByTestId('formula')).toHaveText('y = (x1 > 0) xor (x2 > 0)');
	version = await waitForResult(page);

	// edit: fewer rows, the same formulas
	await page.getByRole('button', { name: 'Edit' }).click();
	await expect(dialog).toContainText('Edit dataset');
	await expect(dialog.getByLabel('Feature 3 expression')).toHaveValue('x1 * x2 + normal(0, 0.05)');
	await expect(dialog.getByLabel('Class 1 name')).toHaveValue('different');
	// a sample has at most 100 rows: Save waits
	await dialog.getByLabel('Rows', { exact: true }).fill('101');
	await dialog.getByLabel('Train rows').fill('30');
	await expect(dialog.getByTestId('formula-error')).toContainText("'rows' must be in [2, 100], got 101");
	await expect(dialog.getByRole('button', { name: 'Save' })).toBeDisabled();
	await dialog.getByLabel('Rows', { exact: true }).fill('40');
	await expect(dialog.getByTestId('formula-error')).toHaveCount(0);
	await dialog.getByRole('button', { name: 'Save' }).click();
	await expect(dialog).toBeHidden();
	await expect(page.getByTestId('split')).toHaveText('30 train · 10 test');
	version = await waitForResult(page, version);

	await page.getByRole('button', { name: 'Remove' }).click();
	await expect(select.locator('optgroup[label="Created"]')).toHaveCount(0);
	await expect(select).toHaveValue('iris');
	await waitForResult(page, version);

	expect(errors).toEqual([]);
});
