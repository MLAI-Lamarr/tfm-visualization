/**
 * Row bands and the row dialog: a click on a row's band pins the row (on a collapsed gap's band it
 * expands the gap); a click on a strip pins its row and opens the row dialog (the row's inputs,
 * steps and outputs), where inputs lead upstream and ‹ / › / ↑ / ↓ step through the rows.
 * Runs against the published model (scripts/publish_web.py).
 */
import { expect, test, type Page } from '@playwright/test';

const caption = (page: Page) => page.getByTestId('accuracy-caption');
const dialog = (page: Page) => page.getByTestId('row-dialog');
const band = (page: Page, row: number) => page.locator(`[data-band-row="${row}"]`);

/** A point on a band in the gap between the input table and the first section: nothing else takes the click there */
async function bandPoint(page: Page, selector: string) {
	const input = (await page.locator('.flow > .input').boundingBox())!;
	const box = (await page.locator(selector).boundingBox())!;
	return { x: input.x + input.width + 8, y: box.y + box.height / 2 };
}

/** Click a flow column's strip at a row's height */
async function clickStrip(page: Page, stage: string, row: number) {
	const y = (await band(page, row).boundingBox())!;
	const center = y.y + y.height / 2;
	for (const canvas of await page.locator(`[data-stage="${stage}"] canvas`).all()) {
		const box = (await canvas.boundingBox())!;
		if (box.y <= center && center < box.y + box.height) {
			await canvas.scrollIntoViewIfNeeded();
			const now = (await canvas.boundingBox())!;
			await page.mouse.click(now.x + now.width / 2, now.y + (center - box.y));
			return;
		}
	}
	throw new Error(`no strip of ${stage} at row ${row}`);
}

test.beforeEach(async ({ page }) => {
	await page.goto('/');
	await expect(page.getByTestId('status')).toHaveText(/Up to date/, { timeout: 120_000 });
	await expect(caption(page)).toContainText('Test row 51'); // nothing pinned: the first test row
});

test('a click on a row band pins the row, on a collapsed gap expands it', async ({ page }) => {
	const test52 = await bandPoint(page, '[data-band-row="52"]');
	await page.mouse.move(test52.x, test52.y);
	await expect(band(page, 52)).toHaveClass(/hovered/);
	await page.mouse.click(test52.x, test52.y);
	await expect(caption(page)).toContainText('Test row 53');
	await expect(band(page, 52)).toHaveClass(/pinned/);
	await page.mouse.click(test52.x, test52.y); // a second click keeps the row pinned
	await expect(caption(page)).toContainText('Test row 53');

	const train45 = await bandPoint(page, '[data-band-row="45"]');
	await page.mouse.click(train45.x, train45.y);
	await expect(caption(page)).toContainText('Train row 46');

	const gap = await bandPoint(page, '[data-band-gap="train"]');
	await page.mouse.click(gap.x, gap.y);
	await expect(page.getByRole('button', { name: /hide 40 train rows/ })).toBeVisible();
	await expect(band(page, 0)).toHaveCount(1);
	// the expanded gap's line (now above the rows it shows) hides them again
	const shown = await bandPoint(page, '[data-band-gap="train"]');
	await page.mouse.click(shown.x, shown.y);
	await expect(page.getByRole('button', { name: /40 more train rows/ })).toBeVisible();
	await expect(band(page, 0)).toHaveCount(0);
	await expect(dialog(page)).toBeHidden();
});

test('a strip click opens the row dialog; inputs lead upstream, rows step', async ({ page }) => {
	await clickStrip(page, 'embedding', 52);
	await expect(dialog(page)).toBeVisible();
	await expect(dialog(page).locator('h2')).toHaveText('Embedding · Embedding');
	await expect(dialog(page)).toContainText('Test row 53');
	await expect(dialog(page).locator('[data-group="input"]')).toHaveCount(2); // model input, label
	await expect(dialog(page).locator('[data-group="output"] canvas')).toHaveCount(1);
	await expect(caption(page)).toContainText('Test row 53');

	// upstream: the model input, computed by preprocessing
	await dialog(page).getByRole('button', { name: /Model input/ }).click();
	await expect(dialog(page).locator('h2')).toHaveText('Preprocessing · Model input');

	await dialog(page).getByRole('button', { name: 'Next row' }).click();
	await expect(page.getByTestId('row-dialog-row')).toHaveText('Row 54');
	await page.keyboard.press('ArrowDown');
	await expect(page.getByTestId('row-dialog-row')).toHaveText('Row 55');
	await page.keyboard.press('Escape');
	await expect(dialog(page)).toBeHidden();
	await expect(caption(page)).toContainText('Test row 55');
});

test('Q / K / V and add & norm strips show their computation', async ({ page }) => {
	await page.getByRole('button', { name: 'Next layer' }).click(); // layer 2: its input is layer 1's output
	await clickStrip(page, 'qkv-scores', 47);
	await expect(dialog(page).locator('h2')).toHaveText('ICL layer 2 · Query / Key / Value');
	await expect(dialog(page)).toContainText('head 1');
	await expect(dialog(page).locator('[data-group="output"]')).toHaveCount(3);
	// Q, K, V are what this dialog computes: their formulas, no links back to the dialog itself
	await expect(dialog(page).locator('[data-group="output"] button')).toHaveCount(0);
	await expect(dialog(page).locator('[data-group="output"] .formula annotation').first()).toHaveText('Q = x W_Q');
	await expect(dialog(page).locator('[data-group="input"]')).toContainText('ICL layer 1 · Add & norm');

	await dialog(page).locator('[data-group="input"] button').click();
	await expect(dialog(page).locator('h2')).toHaveText('ICL layer 1 · Add & norm');
	await expect(page.getByTestId('layer')).toHaveText('Layer 1 / 12');
	// inputs h and MLP output; residual, mean, std, normalized; the output
	await expect(dialog(page).locator('[data-group="input"]')).toHaveCount(2);
	await expect(dialog(page).locator('[data-group="step"]')).toHaveCount(4);
	await expect(dialog(page).locator('[data-group="output"]')).toHaveCount(1);
	await expect(dialog(page)).toContainText('Train row 48');
	await page.keyboard.press('Escape');
	await expect(dialog(page)).toBeHidden();
});

test('a logit-lens cell explains how its decoder reads the row', async ({ page }) => {
	const lens = page.locator('[data-col="logit-lens"] svg[role="presentation"]');
	await lens.nth(12).click({ position: { x: 1 * 6 + 2, y: 10 } }); // row 53 (after rows 41-52), layer 2
	await expect(dialog(page).locator('h2')).toHaveText('Logit lens · layer 2 probe');
	const readout = page.getByTestId('readout');
	await expect(readout.getByTestId('decoder')).toContainText('Layer 2 probe');
	await expect(readout.getByTestId('class-bars').locator('.bar-row')).toHaveCount(3);
	await expect(readout.getByTestId('class-bars').locator('.predicted')).toHaveCount(1);
	await expect(readout.getByTestId('verdict')).toContainText(/✓ correct|✗ wrong/);
	// the trajectory: one line per class, a marker per class and decoder (12 probes + final)
	const trajectory = readout.getByTestId('trajectory');
	await expect(trajectory.locator('polyline')).toHaveCount(3);
	await expect(trajectory.locator('circle')).toHaveCount(3 * 13);
	// clicking the final decoder's column switches the dialog to the prediction
	await trajectory.locator('rect.hit').last().click();
	await expect(dialog(page).locator('h2')).toHaveText('Prediction · Prediction');
	await expect(readout.getByTestId('decoder')).toContainText('Final decoder');
	// a train row: no prediction, its label is part of the input
	await dialog(page).getByRole('button', { name: 'Previous row' }).click();
	await dialog(page).getByRole('button', { name: 'Previous row' }).click();
	await dialog(page).getByRole('button', { name: 'Previous row' }).click();
	await expect(dialog(page)).toContainText('Train row 50');
	await expect(readout.getByTestId('verdict')).toContainText('No prediction');
});
