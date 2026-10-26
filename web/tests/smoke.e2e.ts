/**
 * Smoke test against the published model (run scripts/publish_web.py first): the app loads the
 * model, runs the iris preset, renders every stage, and reruns after edits.
 */
import { expect, test, type Page } from '@playwright/test';

const status = (page: Page) => page.getByTestId('status');

async function waitForResult(page: Page, after = -1) {
	await expect(status(page)).toHaveText(/Up to date/, { timeout: 120_000 });
	const version = Number(await status(page).getAttribute('data-result-version'));
	expect(version).toBeGreaterThan(after);
	return version;
}

test('loads, runs and reruns on edits', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));

	await page.goto('/');
	let version = await waitForResult(page);
	expect(await page.evaluate(() => crossOriginIsolated)).toBe(true); // multi-threaded onnxruntime
	await expect(page.getByTestId('accuracy')).toContainText('Test accuracy');
	// one stage per view-spec stage, each with a renderer
	await expect(page.locator('.stage')).toHaveCount(17);
	await expect(page.locator('td.pred').filter({ hasText: /\w/ })).toHaveCount(10);

	// live mode: editing a cell reruns the model
	await page.getByLabel('row 55 petal length (cm)').fill('6.5');
	version = await waitForResult(page, version);

	// manual mode: edits wait for Run
	await page.getByLabel('Live').uncheck();
	await page.getByLabel('row 56 petal width (cm)').fill('0.1');
	await expect(status(page)).toHaveText('Input changed');
	await page.getByRole('button', { name: 'Run' }).click();
	version = await waitForResult(page, version);

	// rows and split
	await page.getByRole('button', { name: '+ Add row' }).click();
	await page.getByRole('button', { name: 'Run' }).click();
	version = await waitForResult(page, version);
	await page.getByRole('button', { name: 'delete row 0' }).click();
	await page.getByLabel('Train rows').fill('40');
	await page.getByRole('button', { name: 'Run' }).click();
	await waitForResult(page, version);
	await expect(page.locator('.count')).toHaveText('40 train · 20 test');

	expect(errors).toEqual([]);
});
