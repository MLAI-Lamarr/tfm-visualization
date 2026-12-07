/**
 * The guided tour (published models, run scripts/publish_web.py first): the setup steps spotlight the real
 * controls, the forward pass waits for the result and locks the input, sections reveal their columns in turn
 * (unvisited ones stay hidden, the attention computes cell by cell with arrows from Q and K, the ICL layer flips
 * through every layer, the logit lens fills along), the
 * predictions stay back until the prediction step, and ending the tour (Finish or Esc) shows everything again
 * and restores the collapsed sections.
 */
import { expect, test, type Page } from '@playwright/test';

const card = (page: Page) => page.getByTestId('tour-card');
const next = (page: Page) => card(page).getByRole('button', { name: 'Next ›' });
const hidden = (page: Page, section: string) => page.locator(`[data-section="${section}"] [data-col][data-reveal]`);

async function start(page: Page) {
	await page.goto('/');
	await expect(page.getByTestId('status')).toHaveText(/Up to date/, { timeout: 120_000 });
	await page.getByTestId('tour-start').click();
	await expect(card(page)).toBeVisible();
}

test('walks from the task to the prediction', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	await start(page);

	// setup: the task, the model (with a line per model), the dataset
	await expect(card(page)).toHaveAttribute('data-step', 'task');
	await expect(card(page)).toContainText('Pick a task');
	await expect(card(page).locator('.options .current')).toContainText('Classification');
	await next(page).click();
	await expect(card(page)).toHaveAttribute('data-step', 'model');
	await expect(card(page).locator('.options .current')).toContainText('TabPFN v1');
	await expect(card(page).locator('.options li')).toHaveCount(3); // TabPFN v1, Kumo Tabular, TabICLv2
	await next(page).click();
	await expect(card(page)).toHaveAttribute('data-step', 'dataset');
	await expect(card(page).locator('.options .current')).toContainText('Iris');

	// the forward pass: every section hidden, the predictions too, the first test row pinned
	await next(page).click();
	await expect(card(page)).toHaveAttribute('data-step', 'input');
	await expect(hidden(page, 'layer').first()).toBeAttached();
	await expect(page.locator('[data-section="layer"] [data-reveal="0"]').first()).toBeAttached();
	await expect(page.locator('td.pred').filter({ hasText: /\S/ })).toHaveCount(0);
	await expect(page.locator('.band.pinned')).toHaveCount(1);

	// Preprocessing opens and fills; the sections after it stay hidden
	await next(page).click();
	await expect(card(page)).toHaveAttribute('data-step', 'preprocess');
	await expect(card(page).getByRole('link')).toHaveCount(3);
	await expect(page.locator('[data-section="preprocess"] [data-col]')).toHaveCount(4);
	await card(page).getByRole('button', { name: 'Skip' }).click();
	await expect(hidden(page, 'preprocess')).toHaveCount(0);
	await expect(hidden(page, 'embedding')).toHaveCount(1);

	// the ICL layer: layer 1 cascades, then the pager flips to layer 12 while the logit lens fills
	await next(page).click();
	await next(page).click();
	await expect(card(page)).toHaveAttribute('data-step', 'layer');
	await expect(page.locator('[data-section="layer"] [data-testid="layer"]')).toHaveText('Layer 1 / 12');
	// the scores matrix computes cell by cell: arrows from Q and K into the cell, the matrix's own arrows wait
	await expect(page.getByTestId('tour-computing')).toBeVisible({ timeout: 10_000 });
	await expect(page.locator('[data-section="layer"] [data-col="scores"][data-computing]')).toBeAttached();
	await expect(page.getByTestId('tour-computing').locator('path.arrow.query')).toHaveCount(1);
	await card(page).getByRole('button', { name: '4×' }).click();
	await expect(page.locator('[data-section="layer"] [data-testid="layer"]')).toHaveText('Layer 12 / 12', { timeout: 20_000 });
	await expect(page.getByTestId('tour-computing')).toHaveCount(0);
	await expect(page.locator('[data-computing]')).toHaveCount(0);
	await expect(card(page).getByRole('button', { name: 'Skip' })).toHaveCount(0, { timeout: 10_000 });
	await expect(hidden(page, 'layer')).toHaveCount(0);
	await expect(page.locator('[data-col="logit-lens"]')).toHaveAttribute('data-reveal', ''); // L1 … L12, not Out

	// the prediction finishes the lens and shows ŷ
	await next(page).click();
	await expect(card(page)).toHaveAttribute('data-step', 'final');
	await expect(hidden(page, 'final')).toHaveCount(0, { timeout: 10_000 }); // still at 4×
	await expect(page.locator('td.pred').filter({ hasText: /\S/ }).first()).toBeVisible();

	await next(page).click();
	await expect(card(page)).toHaveAttribute('data-step', 'wrapup');
	await expect(page.getByTestId('tour-score')).toContainText('% of the test rows right');
	await card(page).getByRole('button', { name: 'Finish' }).click();
	await expect(card(page)).toHaveCount(0);
	await expect(page.locator('[data-reveal]')).toHaveCount(0);
	await expect(page.getByRole('button', { name: 'Expand Preprocessing' })).toBeVisible(); // collapsed again
	expect(errors).toEqual([]);
});

test('keys step through the tour, the input stays locked, Esc ends it', async ({ page }) => {
	await start(page);
	for (let i = 0; i < 4; i++) await page.keyboard.press('ArrowRight');
	await expect(card(page)).toHaveAttribute('data-step', 'preprocess');
	await page.keyboard.press('ArrowLeft');
	await expect(card(page)).toHaveAttribute('data-step', 'input');
	// the split can't move while the tour runs
	const border = page.locator('[data-split-handle]');
	const before = await page.getByTestId('status').getAttribute('data-result-version');
	await border.focus();
	await page.keyboard.press('ArrowUp');
	await expect(page.locator('.band.row.test')).toHaveCount(10);
	await expect(page.getByTestId('status')).toHaveAttribute('data-result-version', before!);
	await page.keyboard.press('Escape');
	await expect(card(page)).toHaveCount(0);
	await expect(page.locator('[data-reveal]')).toHaveCount(0);
	await expect(page.locator('td.pred').filter({ hasText: /\S/ }).first()).toBeVisible();
});
