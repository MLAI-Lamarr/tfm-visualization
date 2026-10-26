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
	// one card per view-spec stage, with one layer and one head shown
	await expect(page.locator('.stage')).toHaveCount(16);
	await expect(page.locator('.stage').filter({ has: page.locator('canvas, ul') })).toHaveCount(16);
	await expect(page.locator('td.pred').filter({ hasText: /\w/ })).toHaveCount(10);

	// navigation: layer pager, head stack, enlarged stage, row focus
	await page.getByRole('button', { name: 'Layer 5' }).click();
	await expect(page.getByTestId('layer')).toHaveText('Layer 5 / 11');
	await expect(page.locator('[data-section="layer"] h2')).toHaveText('Layer 5');
	await page.getByRole('button', { name: 'Next layer' }).click();
	await expect(page.getByTestId('layer')).toHaveText('Layer 6 / 11');
	await page.getByRole('button', { name: 'Next head' }).first().click();
	await expect(page.getByTestId('head')).toHaveText('Head 1 / 3');
	await page.getByRole('button', { name: 'Head 3', exact: true }).click();
	await expect(page.getByTestId('head')).toHaveText('Head 3 / 3');
	await page.locator('[data-stage="probs"] .title').click();
	await expect(page.getByRole('dialog')).toContainText('Layer 6 · Attention');
	await expect(page.getByRole('dialog')).toContainText('Head 3 / 3');
	await page.keyboard.press('Escape');
	await expect(page.getByRole('dialog')).toBeHidden();
	await page.getByRole('button', { name: 'Focus this row' }).nth(55).click();
	await expect(page.getByTestId('accuracy-caption')).toContainText('Test row 55');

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
