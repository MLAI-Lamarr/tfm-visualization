/**
 * Clicking rows in the attention part's two matrices (scores = Q·Kᵀ, attention = probabilities),
 * in any order: every click pins its row, the arrows follow the pinned row, and the value arrows
 * appear only while the row was pinned in the attention matrix. Arrows must never block a click.
 * Runs against the published model (scripts/publish_web.py).
 */
import { expect, test, type Page } from '@playwright/test';

/** Matrix side in the flow (AttentionMatrix's SIZE) and the iris preset's row count */
const SIZE = 320;
const ROWS = 60;

const matrix = (page: Page, stage: 'scores' | 'probs') => page.locator(`[data-stage="${stage}"] canvas`);
const valueArrows = (page: Page) => page.locator('[data-stage="scores"] svg.value');
const caption = (page: Page) => page.getByTestId('accuracy-caption');

/** Click a row of a matrix; a short timeout so an element covering the matrix fails fast */
async function clickRow(page: Page, stage: 'scores' | 'probs', row: number) {
	await matrix(page, stage).click({ position: { x: 20, y: ((row + 0.5) / ROWS) * SIZE }, timeout: 5_000 });
}

test.beforeEach(async ({ page }) => {
	await page.goto('/');
	await expect(page.getByTestId('status')).toHaveText(/Up to date/, { timeout: 120_000 });
	await expect(caption(page)).toContainText('Test row 51'); // nothing pinned: the first test row
});

test('the scores matrix stays clickable after a click in the attention matrix', async ({ page }) => {
	await clickRow(page, 'probs', 52);
	await expect(caption(page)).toContainText('Test row 53');
	await expect(valueArrows(page).locator('.arrow')).toHaveCount(11);

	await clickRow(page, 'scores', 55);
	await expect(caption(page)).toContainText('Test row 56');
	await expect(valueArrows(page)).toHaveCount(0);
	// the top row, right under where the value arrows ran
	await clickRow(page, 'probs', 52);
	await clickRow(page, 'scores', 0);
	await expect(caption(page)).toContainText('Train row 1');
	await expect(valueArrows(page)).toHaveCount(0);
});

test('the attention matrix stays clickable after a click in the scores matrix', async ({ page }) => {
	await clickRow(page, 'scores', 55);
	await expect(caption(page)).toContainText('Test row 56');
	await expect(valueArrows(page)).toHaveCount(0);

	await clickRow(page, 'probs', 55); // same row, now from the attention matrix: value arrows
	await expect(caption(page)).toContainText('Test row 56');
	await expect(valueArrows(page)).toHaveCount(1);
});

test('clicking the pinned row again in the same matrix keeps it pinned', async ({ page }) => {
	for (const stage of ['scores', 'probs'] as const) {
		await clickRow(page, stage, 57);
		await expect(caption(page)).toContainText('Test row 58');
		await clickRow(page, stage, 57);
		await expect(caption(page)).toContainText('Test row 58');
		await expect(valueArrows(page)).toHaveCount(stage === 'probs' ? 1 : 0);
	}
});

test('the value arrows follow the pinned row across rows, layers and heads', async ({ page }) => {
	await clickRow(page, 'probs', 52);
	await clickRow(page, 'probs', 58);
	await expect(caption(page)).toContainText('Test row 59');
	await expect(valueArrows(page)).toHaveCount(1);

	await page.getByRole('button', { name: 'Next layer' }).click();
	await expect(page.getByTestId('layer')).toHaveText('Layer 2 / 12');
	await expect(valueArrows(page)).toHaveCount(1);
	await page.getByRole('button', { name: 'Next head' }).click();
	await expect(valueArrows(page)).toHaveCount(1);

	// both matrices still take clicks in the new layer and head
	await clickRow(page, 'scores', 51);
	await expect(caption(page)).toContainText('Test row 52');
	await expect(valueArrows(page)).toHaveCount(0);
	await clickRow(page, 'probs', 53);
	await expect(valueArrows(page)).toHaveCount(1);
});

test('pinning outside the matrices removes the value arrows, and the matrices stay clickable', async ({ page }) => {
	await clickRow(page, 'probs', 52);
	await page.getByRole('button', { name: 'Pin row 55' }).click();
	await expect(caption(page)).toContainText('Test row 55');
	await expect(valueArrows(page)).toHaveCount(0);

	await clickRow(page, 'probs', 56);
	await expect(valueArrows(page)).toHaveCount(1);
	await clickRow(page, 'scores', 56);
	await expect(valueArrows(page)).toHaveCount(0);
});
