/**
 * The plot dialog against the published model: the rows as a scatter plot, the decision regions
 * filled chunk by chunk from background runs, misclassified marks matching the accuracy, the slice
 * of the off-axis features (train medians, then the pinned row's values), the layer pager, and a
 * two-feature dataset without a slice.
 */
import { expect, test, type Page } from '@playwright/test';

const status = (page: Page) => page.getByTestId('status');
const upToDate = (page: Page) => expect(status(page)).toHaveText(/Up to date/, { timeout: 120_000 });

async function regionsDone(page: Page) {
	const regions = page.getByTestId('regions');
	await expect(regions).toHaveAttribute('data-total', '12');
	await expect(regions).toHaveAttribute('data-done', '12', { timeout: 120_000 });
	// every grid point painted
	const painted = await regions.evaluate((canvas: HTMLCanvasElement) => {
		const data = canvas.getContext('2d')!.getImageData(0, 0, canvas.width, canvas.height).data;
		let n = 0;
		for (let i = 3; i < data.length; i += 4) if (data[i] > 0) n++;
		return n;
	});
	expect(painted).toBe(48 * 48);
}

test('plots the rows and the decision regions', async ({ page }) => {
	const errors: string[] = [];
	page.on('pageerror', (e) => errors.push(e.message));
	await page.goto('/');
	await upToDate(page);

	await page.getByTestId('plot').click();
	const dialog = page.getByTestId('plot-dialog');
	await expect(dialog).toBeVisible();
	await expect(dialog.getByTestId('point')).toHaveCount(60); // iris: 50 train + 10 test rows
	await regionsDone(page);

	// the crossed test rows are the misclassified ones: 10 test rows
	const caption = dialog.getByTestId('plot-caption');
	await expect(caption).toContainText('Final prediction');
	const accuracy = Number((await caption.textContent())!.match(/accuracy (\d+)%/)![1]) / 100;
	await expect(dialog.getByTestId('wrong')).toHaveCount(Math.round(10 * (1 - accuracy)));

	// four features: the other two are held at the train medians, then at the pinned row's values
	await expect(dialog.getByTestId('plot-slice')).toContainText('train medians');
	await dialog.locator('[data-testid="point"][data-row="55"]').dispatchEvent('click');
	await expect(dialog.getByTestId('plot-slice')).toContainText("row 56's values");
	await expect(dialog.getByTestId('pinned-point')).toHaveCount(1);
	await regionsDone(page);

	// choosing y's feature for x swaps the axes
	await dialog.getByTestId('plot-x').selectOption({ index: 1 });
	await expect(dialog.getByTestId('plot-y')).toHaveValue('0');

	// a probe's regions
	await dialog.getByRole('button', { name: 'L1', exact: true }).click();
	await expect(caption).toContainText("Layer 1's probe");
	await regionsDone(page);

	// a two-feature dataset: no slice
	await dialog.getByRole('button', { name: 'Close' }).click();
	await page.getByTestId('dataset').selectOption('xor');
	await upToDate(page);
	await page.getByTestId('plot').click();
	await regionsDone(page);
	await expect(dialog.getByTestId('plot-slice')).toHaveCount(0);
	expect(errors).toEqual([]);
});
