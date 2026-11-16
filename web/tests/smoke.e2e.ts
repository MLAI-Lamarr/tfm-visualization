/**
 * Smoke test against the published model (run scripts/publish_web.py first): the app loads the
 * model, runs the iris preset, renders every stage, and reruns after resampling or moving the split.
 */
import { expect, test, type Page } from '@playwright/test';
import { LAYOUT } from '../src/lib/layout.ts';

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
	// one flow column per structure stage (Q, K, V share one; context and attention output are only
	// in the attention dialog), with one layer and one head shown; Preprocessing starts collapsed
	await expect(page.locator('.stage')).toHaveCount(9);
	await page.getByRole('button', { name: 'Expand Preprocessing' }).click();
	await expect(page.locator('.stage')).toHaveCount(12);
	await expect(page.locator('[data-section]')).toHaveCount(4);
	// the sections under their module bars; TabPFN v1 has no compression module
	await expect(page.locator('[data-module] .module-bar')).toHaveText(['Input Module', 'ICL Module', 'Output Module']);
	await expect(page.locator('[data-module="input"] [data-section]')).toHaveCount(2);
	await page.locator('[data-module="icl"] .module-bar').hover();
	await expect(page.getByRole('tooltip')).toContainText('ICL Module');
	await expect(page.getByRole('tooltip')).toContainText('attends to the train rows');
	// preprocessing, embedding, attention, MLP, prediction, logit lens
	await expect(page.locator('[data-part]')).toHaveCount(6);
	await expect(page.locator('.arc')).toHaveCount(2); // residual arcs into both add & norm columns
	await page.getByRole('button', { name: 'Collapse ICL layer' }).click();
	await expect(page.locator('[data-section="layer"] .stage')).toHaveCount(1);
	await expect(page.locator('.arc')).toHaveCount(0);
	await page.getByRole('button', { name: 'Expand ICL layer' }).click();
	await expect(page.locator('[data-section="layer"] .stage')).toHaveCount(6);
	// the scores matrix: an arrow from each listed train row's K (rows 40-49), one from the brace for
	// the collapsed rows 0-39 and one from the first test row's Q, into that row; the attention
	// matrix: one softmax arrow
	const scores = page.locator('[data-stage="scores"]');
	await expect(scores.locator('.arrow')).toHaveCount(11);
	await expect(scores.locator('.brace')).toHaveCount(1);
	await expect(scores.locator('.query')).toHaveCount(1); // from the first test row's Q sub-strip
	await expect(page.locator('[data-stage="probs"] .link text')).toHaveText('softmax');
	await expect(page.locator('[data-stage="scores"] .headline')).toHaveText('Q K Matrix');
	await expect(page.locator('[data-stage="probs"] .headline')).toHaveText('Attention Matrix');
	// a click in the attention matrix pins the row and adds the value arrows (around the top of the
	// scores matrix); pinning anywhere else removes them. 320 px for 60 rows: row 52 is at y = 52.5 · 320 / 60
	await expect(scores.locator('svg.value')).toHaveCount(0);
	await page.locator('[data-stage="probs"] canvas').click({ position: { x: 20, y: 280 } });
	await expect(scores.locator('svg.value .arrow')).toHaveCount(11);
	await page.getByRole('button', { name: 'Pin row 54' }).click();
	await expect(scores.locator('svg.value')).toHaveCount(0);
	await page.getByRole('button', { name: 'Pin row 54' }).click(); // a second click keeps it pinned
	await expect(page.getByTestId('accuracy-caption')).toContainText('Test row 54');
	await expect(page.getByRole('button', { name: 'Collapse Embedding' })).toHaveCount(0); // one stage: nothing to collapse
	await page.getByRole('button', { name: 'Collapse Prediction' }).click();
	await expect(page.locator('[data-col="logit-lens"]')).toHaveCount(0);
	await page.getByRole('button', { name: 'Expand Prediction' }).click();
	await expect(page.locator('[data-col="logit-lens"]')).toHaveCount(1);

	// the table: 10 rows on each side of the border, the rest collapsed (iris has only 10 test rows)
	await expect(page.getByTestId('split')).toHaveText('50 train · 10 test');
	await expect(page.locator('td.pred').filter({ hasText: /\w/ })).toHaveCount(10);
	await expect(page.getByRole('button', { name: /more test rows/ })).toHaveCount(0);
	await page.getByRole('button', { name: /more train rows/ }).click();
	await expect(page.locator('tbody td.index')).toHaveCount(60);
	await page.getByRole('button', { name: /hide 40 train rows/ }).click();
	// train rows get no prediction: gray placeholders in the prediction column and the logit lens
	await expect(page.locator('[data-col="final"] .bar .train')).toHaveCount(10);
	await expect(page.locator('[data-col="logit-lens"] svg').nth(0).locator('rect.train')).toHaveCount(13);
	await expect(page.locator('thead th.num')).toHaveCount(1);
	await page.getByRole('button', { name: '… 3' }).click();
	await expect(page.locator('thead th.num')).toHaveCount(4);

	// navigation: layer pager (header and logit-lens summary), head pager, enlarged stage
	await page.getByRole('button', { name: 'Layer 6' }).click();
	await expect(page.getByTestId('layer')).toHaveText('Layer 6 / 12');
	await expect(page.locator('[data-section="layer"] h2')).toHaveText('ICL layer 6');
	await page.getByRole('button', { name: 'Next layer' }).click();
	await expect(page.getByTestId('layer')).toHaveText('Layer 7 / 12');
	for (const head of [1, 2, 3]) {
		await page.getByRole('button', { name: 'Next head' }).click();
		await expect(page.getByTestId('head')).toHaveText(`Head ${head + 1} / 4`);
	}
	await page.locator('[data-stage="qkv-scores"] .title').click();
	await expect(page.getByRole('dialog')).toContainText('ICL layer 7 · Query / Key / Value');
	await expect(page.getByTestId('qkv').locator('canvas')).toHaveCount(3);
	await page.keyboard.press('Escape');
	await page.locator('[data-stage="probs"] .title').click();
	await expect(page.getByRole('dialog')).toContainText('ICL layer 7 · Attention');
	await expect(page.getByRole('dialog')).toContainText('Head 4 / 4');
	// probabilities, then context and attention output over every row, joined at the pinned row
	await expect(page.getByTestId('attention-steps').locator('[data-step]')).toHaveCount(3);
	await expect(page.getByTestId('attention-steps').locator('.row-arrow')).toHaveCount(2);
	await page.keyboard.press('Escape');
	await expect(page.getByRole('dialog')).toBeHidden();

	// hover highlights the row across the flow; click pins it
	await page.locator('tbody tr').filter({ has: page.getByRole('button', { name: 'Pin row 54' }) }).hover();
	await expect(page.locator('.band.hovered')).toHaveCount(1);
	await expect(page.getByTestId('accuracy-caption')).toContainText('Test row 54');
	await page.getByRole('button', { name: 'Pin row 53' }).click();
	await expect(page.getByTestId('accuracy-caption')).toContainText('Test row 53');
	await page.getByRole('button', { name: 'Pin row 48' }).click();
	await expect(page.getByTestId('accuracy-caption')).toContainText('Train row 48');
	await page.getByRole('button', { name: 'Pin row 48' }).click(); // a second click keeps it pinned
	await expect(page.getByTestId('accuracy-caption')).toContainText('Train row 48');

	// logit lens per row: a cell pins its row and shows its layer (cells are 5 px + 1 px gap)
	const lensRows = page.locator('[data-col="logit-lens"] svg[role="presentation"]');
	await expect(lensRows).toHaveCount(20);
	await lensRows.nth(12).click({ position: { x: 4 * 6 + 2, y: 10 } }); // row 52 (after rows 40-51), layer 4
	await expect(page.getByTestId('layer')).toHaveText('Layer 5 / 12');
	await expect(page.getByTestId('accuracy-caption')).toContainText('Test row 53');
	// ... and opens that probe's row dialog
	await expect(page.getByTestId('row-dialog')).toContainText('Logit lens · layer 5 probe');
	await page.keyboard.press('Escape');
	await expect(page.getByTestId('row-dialog')).toBeHidden();

	// add & norm breakdown: every step as a row-aligned column
	await page.locator('[data-stage="post_attn"] .title').click();
	await expect(page.getByRole('dialog')).toContainText('ICL layer 5 · Add & norm');
	await expect(page.getByTestId('breakdown').locator('[data-step]')).toHaveCount(7);
	await expect(page.getByTestId('breakdown').locator('canvas').first()).toBeVisible();
	await page.keyboard.press('Escape');
	await expect(page.getByRole('dialog')).toBeHidden();
	// clicking a residual arc's label opens the same breakdown, starting with the pinned row's math
	await page.locator('[data-section="layer"] .residual text').last().click();
	await expect(page.getByRole('dialog')).toContainText('ICL layer 5 · Add & norm');
	await expect(page.getByTestId('breakdown-math')).toContainText('The computation for test row 53');
	await expect(page.getByTestId('breakdown-math').locator('.formula')).toHaveCount(7);
	await page.keyboard.press('Escape');
	await expect(page.getByRole('dialog')).toBeHidden();

	// live mode: resampling reruns the model
	await page.getByRole('button', { name: 'Resample' }).click();
	await expect(page.getByTestId('sample')).toHaveText('sample 2 / 20');
	version = await waitForResult(page, version);

	// manual mode: moving the split waits for Run
	await page.getByLabel('Live').uncheck();
	const split = page.getByRole('slider', { name: 'Train/test split' });
	await split.focus();
	await page.keyboard.press('PageUp'); // focus stays on the border while it moves
	await page.keyboard.press('ArrowDown');
	await page.keyboard.press('ArrowDown');
	await page.keyboard.press('ArrowDown');
	await page.keyboard.press('ArrowDown');
	await expect(page.getByTestId('split')).toHaveText('49 train · 11 test');
	await expect(status(page)).toHaveText('Input changed');
	await page.getByRole('button', { name: 'Run' }).click();
	version = await waitForResult(page, version);

	// dragging the border down by three rows (earlier clicks may have scrolled the flow sideways)
	await split.scrollIntoViewIfNeeded();
	const box = (await split.boundingBox())!;
	await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2);
	await page.mouse.down();
	await page.mouse.move(box.x + box.width / 2, box.y + box.height / 2 + 3 * LAYOUT.row, { steps: 6 });
	await page.mouse.up();
	await expect(page.getByTestId('split')).toHaveText('52 train · 8 test');
	await page.getByRole('button', { name: 'Run' }).click();
	version = await waitForResult(page, version);

	// the border stops where the last class would lose its only train row
	await split.focus();
	for (let i = 0; i < 15; i++) await page.keyboard.press('PageUp');
	const min = Number(await split.getAttribute('aria-valuemin'));
	expect(min).toBeGreaterThan(1);
	await expect(split).toHaveAttribute('aria-valuenow', String(min));
	await page.keyboard.press('ArrowUp');
	await expect(split).toHaveAttribute('aria-valuenow', String(min));

	expect(errors).toEqual([]);
});

test('switches to synthetic datasets', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));

	await page.goto('/');
	let version = await waitForResult(page);
	const select = page.getByTestId('dataset');
	await expect(select.locator('optgroup')).toHaveCount(2); // Real, Synthetic
	await expect(page.getByTestId('formula')).toHaveCount(0); // iris has no label rule

	await select.selectOption('xor');
	await expect(page.getByTestId('formula')).toHaveText('y = (x1 > 0) xor (x2 > 0)');
	version = await waitForResult(page, version);
	await expect(page.getByTestId('split')).toHaveText('50 train · 10 test');
	await expect(page.locator('td.pred').filter({ hasText: /\w/ })).toHaveCount(10);

	// 9 classes, 72 rows
	await select.selectOption('int_sum');
	await expect(page.getByTestId('split')).toHaveText('54 train · 18 test'); // loaded: then it reruns
	version = await waitForResult(page, version);
	await expect(page.getByTestId('sample')).toHaveText('sample 1 / 20');

	expect(errors).toEqual([]);
});
