/**
 * Two models (run scripts/publish_web.py first): the header's model picker, ?model= in the URL,
 * one layer pager per per-layer section, residual arcs of pre-norm blocks and the raw logit lens
 * of a model without trained probes (Kumo Tabular).
 */
import { expect, test, type Page } from '@playwright/test';

const status = (page: Page) => page.getByTestId('status');
const upToDate = (page: Page) => expect(status(page)).toHaveText(/Up to date/, { timeout: 240_000 });
const section = (page: Page, id: string) => page.locator(`[data-section="${id}"]`);

test('switches models, keeping the input, and pages each section on its own', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));

	await page.goto('/');
	await upToDate(page);
	await expect(page.getByTestId('model')).toHaveValue('tabpfn_v1'); // the first published model
	await page.getByTestId('dataset').selectOption('penguins');
	await upToDate(page);
	await page.getByRole('button', { name: 'Pin row 54' }).click();

	await page.getByTestId('model').selectOption('kumo_tabular');
	await upToDate(page);
	await expect(page).toHaveURL(/\?model=kumo_tabular/);
	// the input stays: dataset and pinned row
	await expect(page.getByTestId('dataset')).toHaveValue('penguins');
	await expect(page.getByRole('button', { name: 'Pin row 54' })).toHaveClass(/pinned/);
	// preprocessing, cell embedding, encoder, row embedding, ICL, prediction
	await expect(page.locator('[data-section]')).toHaveCount(6);
	await expect(page.locator('[data-module] .module-bar'))
		.toHaveText(['Input Module', 'Compression Module', 'ICL Module', 'Output Module']);
	await expect(page.locator('[data-module="compression"] [data-section]')).toHaveCount(2); // encoder, row embedding
	await expect(section(page, 'encoder').locator('h2')).toHaveText('Compression layer 1');

	// one pager per per-layer section
	const encoder = section(page, 'encoder');
	const icl = section(page, 'layer');
	await expect(encoder.getByTestId('layer')).toHaveText('Layer 1 / 4');
	await expect(icl.getByTestId('layer')).toHaveText('Layer 1 / 12');
	await encoder.getByRole('button', { name: 'Next layer' }).click();
	await expect(encoder.getByTestId('layer')).toHaveText('Layer 2 / 4');
	await expect(icl.getByTestId('layer')).toHaveText('Layer 1 / 12');
	await icl.getByRole('button', { name: 'Next head' }).click();
	await expect(icl.getByTestId('head')).toHaveText('Head 2 / 8');

	// pre-norm residual adds get residual arcs: two per ICL layer (the encoder's adds fold into its output columns)
	await expect(encoder.locator('.residual')).toHaveCount(0);
	await expect(icl.locator('.residual')).toHaveCount(2);

	// scores are colored per query row (Kumo's length scale gives whole rows large offsets)
	await icl.locator('[data-stage="scores"] .title').click();
	await expect(page.getByTestId('per-row-colors')).toBeVisible();
	await page.keyboard.press('Escape');

	// the logit lens is the model's own head applied to each layer: named a lens, not a probe
	await expect(page.getByTestId('lens-source')).toContainText('raw logit lens');
	await page.getByRole('button', { name: 'Layer 3', exact: true }).click(); // the summary's column
	await expect(icl.getByTestId('layer')).toHaveText('Layer 3 / 12');
	await expect(encoder.getByTestId('layer')).toHaveText('Layer 2 / 4');

	// a reload keeps the model
	await page.reload();
	await upToDate(page);
	await expect(page.getByTestId('model')).toHaveValue('kumo_tabular');

	// and back to TabPFN v1: its probes are trained
	await page.getByTestId('model').selectOption('tabpfn_v1');
	await upToDate(page);
	await expect(page.locator('[data-section]')).toHaveCount(4);
	await expect(page.getByTestId('lens-source')).toHaveCount(0);
	await expect(section(page, 'layer').getByTestId('layer')).toHaveText('Layer 1 / 12');
	expect(errors).toEqual([]);
});
