/**
 * Smoke test against the published model (run scripts/publish_web.py first): the app loads the
 * model, runs the iris preset, renders every stage, and reruns after resampling or moving the split.
 */
import { expect, test, type Page } from '@playwright/test';

const status = (page: Page) => page.getByTestId('status');

async function waitForResult(page: Page, after = -1) {
	await expect(status(page)).toHaveText(/Up to date/, { timeout: 120_000 });
	const version = Number(await status(page).getAttribute('data-result-version'));
	expect(version).toBeGreaterThan(after);
	return version;
}

test('loads, runs and reruns on input changes', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));

	await page.goto('/');
	let version = await waitForResult(page);
	expect(await page.evaluate(() => crossOriginIsolated)).toBe(true); // multi-threaded onnxruntime
	// one flow column per view-spec stage, with one layer and one head shown
	await expect(page.locator('.stage')).toHaveCount(16);
	await expect(page.locator('[data-section]')).toHaveCount(4);
	await expect(page.locator('[data-part]')).toHaveCount(5); // preprocessing, embedding, attention, MLP, prediction
	await expect(page.locator('.arc')).toHaveCount(2); // residual arcs into both add & norm columns

	// the table: 5 rows on each side of the border, the rest collapsed
	await expect(page.getByTestId('split')).toHaveText('50 train · 10 test');
	await expect(page.locator('td.pred').filter({ hasText: /\w/ })).toHaveCount(5);
	await page.getByRole('button', { name: /more test rows/ }).click();
	await expect(page.locator('td.pred').filter({ hasText: /\w/ })).toHaveCount(10);
	await page.getByRole('button', { name: /more train rows/ }).click();
	await expect(page.locator('tbody td.index')).toHaveCount(60);
	await page.getByRole('button', { name: /hide 45 train rows/ }).click();
	await page.getByRole('button', { name: /hide 5 test rows/ }).click();
	await expect(page.locator('thead th.num')).toHaveCount(1);
	await page.getByRole('button', { name: '… 3' }).click();
	await expect(page.locator('thead th.num')).toHaveCount(4);

	// navigation: layer pager (header and logit-lens summary), head pager, enlarged stage
	await page.getByRole('button', { name: 'Layer 5' }).click();
	await expect(page.getByTestId('layer')).toHaveText('Layer 5 / 11');
	await expect(page.locator('[data-section="layer"] h2')).toHaveText('Layer 5');
	await page.getByRole('button', { name: 'Next layer' }).click();
	await expect(page.getByTestId('layer')).toHaveText('Layer 6 / 11');
	for (const head of [1, 2, 3]) {
		await page.getByRole('button', { name: 'Next head' }).click();
		await expect(page.getByTestId('head')).toHaveText(`Head ${head} / 3`);
	}
	await page.locator('[data-stage="probs"] .title').click();
	await expect(page.getByRole('dialog')).toContainText('Layer 6 · Attention');
	await expect(page.getByRole('dialog')).toContainText('Head 3 / 3');
	await page.keyboard.press('Escape');
	await expect(page.getByRole('dialog')).toBeHidden();

	// hover highlights the row across the flow; click pins it
	await page.locator('tbody tr').filter({ has: page.getByRole('button', { name: 'Pin row 53' }) }).hover();
	await expect(page.locator('.band.hovered')).toHaveCount(1);
	await expect(page.getByTestId('accuracy-caption')).toContainText('Test row 50');
	await page.getByRole('button', { name: 'Pin row 52' }).click();
	await expect(page.getByTestId('accuracy-caption')).toContainText('Test row 52');
	await page.getByRole('button', { name: 'Pin row 47' }).click();
	await expect(page.getByTestId('accuracy-caption')).toContainText('Train row 47');
	await page.getByRole('button', { name: 'Pin row 47' }).click(); // unpin: back to the first test row
	await expect(page.getByTestId('accuracy-caption')).toContainText('Test row 50');

	// live mode: resampling reruns the model
	await page.getByRole('button', { name: 'Resample' }).click();
	await expect(page.getByTestId('sample')).toHaveText('sample 2 / 20');
	version = await waitForResult(page, version);

	// manual mode: moving the split waits for Run
	await page.getByLabel('Live').uncheck();
	const split = page.getByRole('slider', { name: 'Train/test split' });
	await split.focus();
	await page.keyboard.press('ArrowUp');
	await expect(page.getByTestId('split')).toHaveText('49 train · 11 test');
	await expect(status(page)).toHaveText('Input changed');
	await page.getByRole('button', { name: 'Run' }).click();
	version = await waitForResult(page, version);

	// dragging the border down by three rows
	const box = (await split.boundingBox())!;
	await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
	await page.mouse.down();
	await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2 + 3 * 22, { steps: 6 });
	await page.mouse.up();
	await expect(page.getByTestId('split')).toHaveText('52 train · 8 test');
	await page.getByRole('button', { name: 'Run' }).click();
	await waitForResult(page, version);

	expect(errors).toEqual([]);
});
