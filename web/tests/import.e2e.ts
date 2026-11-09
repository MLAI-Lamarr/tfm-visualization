/**
 * Importing a CSV in the browser (run scripts/publish_web.py first): datasets/penguins.csv is
 * rejected for its text columns until they are excluded, imports, runs, survives a reload, can be
 * edited and removed.
 */
import { expect, test, type Page } from '@playwright/test';
import { fileURLToPath } from 'node:url';

const PENGUINS = fileURLToPath(new URL('../../datasets/penguins.csv', import.meta.url));
const status = (page: Page) => page.getByTestId('status');

async function waitForResult(page: Page, after = -1) {
	await expect(status(page)).toHaveText(/Up to date/, { timeout: 120_000 });
	const version = Number(await status(page).getAttribute('data-result-version'));
	expect(version).toBeGreaterThan(after);
	return version;
}

test('imports, edits and removes a CSV dataset', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
	page.on('dialog', (d) => d.accept()); // the confirm() of Remove

	await page.goto('/');
	let version = await waitForResult(page);
	await page.getByRole('button', { name: 'Import CSV' }).click();
	const dialog = page.getByTestId('import-dialog');
	await expect(dialog).toBeVisible();
	await dialog.locator('input[type="file"]').setInputFiles(PENGUINS);

	// the last column (year) is the default target: species is text in a feature column
	await expect(dialog.getByTestId('import-preview').locator('tbody tr')).toHaveCount(8);
	await expect(dialog.getByTestId('import-error')).toContainText("column 'species', row 1: 'Adelie' is not a number");
	const importButton = dialog.getByRole('button', { name: 'Import', exact: true });
	await expect(importButton).toBeDisabled();
	await dialog.getByLabel('Target').selectOption('species');
	await expect(dialog.getByTestId('import-error')).toContainText("column 'island'");
	await dialog.getByRole('button', { name: 'Exclude text columns' }).click();
	await expect(dialog.getByTestId('import-error')).toHaveCount(0);
	await expect(dialog.getByTestId('import-summary')).toHaveText(
		'5 features · 3 classes (Adelie, Chinstrap, Gentoo) · 60 rows, 50 train'
	);
	await dialog.getByLabel('Title').fill('My penguins');
	await importButton.click();
	await expect(dialog).toBeHidden();

	const select = page.getByTestId('dataset');
	await expect(select.locator('optgroup[label="Imported"] option')).toHaveText(['My penguins']);
	await expect(page.getByTestId('split')).toHaveText('50 train · 10 test');
	version = await waitForResult(page, version);
	await expect(page.locator('td.pred').filter({ hasText: /\w/ })).toHaveCount(10);

	// kept in this browser: still there after a reload
	await page.reload();
	await waitForResult(page);
	await expect(select.locator('optgroup[label="Imported"] option')).toHaveText(['My penguins']);
	await select.selectOption({ label: 'My penguins' });
	await expect(page.getByTestId('split')).toHaveText('50 train · 10 test');
	version = await waitForResult(page);

	// edit: fewer rows
	await page.getByRole('button', { name: 'Edit' }).click();
	await expect(dialog).toContainText('Edit imported dataset');
	await expect(dialog.getByLabel('Title')).toHaveValue('My penguins');
	await dialog.getByLabel('Rows', { exact: true }).fill('40');
	await dialog.getByLabel('Train rows').fill('30');
	await expect(dialog.getByTestId('import-summary')).toContainText('40 rows, 30 train');
	await dialog.getByRole('button', { name: 'Save' }).click();
	await expect(dialog).toBeHidden();
	await expect(page.getByTestId('split')).toHaveText('30 train · 10 test');
	version = await waitForResult(page, version);

	// remove: back to the first dataset
	await page.getByRole('button', { name: 'Remove' }).click();
	await expect(select.locator('optgroup[label="Imported"]')).toHaveCount(0);
	await expect(select).toHaveValue('iris');
	await waitForResult(page, version);

	expect(errors).toEqual([]);
});
