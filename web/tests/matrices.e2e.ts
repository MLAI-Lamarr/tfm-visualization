/**
 * The matrices in the flow stand still and stay inside their column (published models; run scripts/publish_web.py
 * first): pinning rows from the column attention matrix, whether the row is hidden in the collapsed train gap, a
 * listed train row or a test row, never moves the token attention matrix; it, its note and its arrow into a key
 * column end above the last row (Kumo's last encoder layer, where a cell is only a key, included); its canvas
 * paints every cell; and every model's queries × keys matrices lie within the rows.
 */
import { expect, test, type Locator, type Page } from '@playwright/test';

const upToDate = (page: Page) => expect(page.getByTestId('status')).toHaveText(/Up to date/, { timeout: 240_000 });

/** rows of the iris preset, train rows, and rows to pin: hidden in the train gap, listed train, test, last test */
const ROWS = 60;
const PINS = [3, 45, 51, 59];

/** pin a row by clicking its row in a rows × rows matrix */
async function pinInMatrix(matrix: Locator, row: number) {
	const box = (await matrix.boundingBox())!;
	await matrix.click({ position: { x: box.width / 2, y: ((row + 0.5) / ROWS) * box.height } });
}

/** a box relative to its section, so scrolling between measurements doesn't count */
async function boxIn(el: Locator, section: Locator) {
	const [b, s] = [(await el.boundingBox())!, (await section.boundingBox())!];
	return { x: Math.round(b.x - s.x), y: Math.round(b.y - s.y), width: Math.round(b.width), height: Math.round(b.height) };
}

/** the flow's row bands: top of the first line, bottom of the last */
const bandsBox = (page: Page) =>
	page.evaluate(() => {
		const lines = [...document.querySelectorAll('[data-band-row], [data-band-gap]')].map((b) => b.getBoundingClientRect());
		return { top: Math.min(...lines.map((r) => r.top)), bottom: Math.max(...lines.map((r) => r.bottom)) };
	});

/** the lowest point the token matrix draws: the matrix, its note and the arrow below it */
const tokenMatrixBottom = (tokenMatrix: Locator) =>
	tokenMatrix.evaluate((el) => {
		const parts = [el.querySelector('.matrix canvas'), el.querySelector('[data-testid="token-matrix-note"]')];
		const bottoms = parts.filter((p): p is Element => !!p).map((p) => p.getBoundingClientRect().bottom);
		for (const path of el.querySelectorAll('path.selected-key, path.key-head')) bottoms.push(path.getBoundingClientRect().bottom);
		return Math.max(...bottoms);
	});

/** every cell of a heatmap canvas is painted (no transparent pixel) */
const fullyPainted = (canvas: Locator) =>
	canvas.evaluate((c: HTMLCanvasElement) => {
		const data = c.getContext('2d')!.getImageData(0, 0, c.width, c.height).data;
		for (let i = 3; i < data.length; i += 4) if (data[i] === 0) return false;
		return c.width > 0 && c.height > 0;
	});

for (const { model, columns, rows } of [
	{ model: 'kumo_tabular', columns: 'encoder', rows: 'encoder' },
	{ model: 'tabicl_v2_classifier', columns: 'columns', rows: 'rows' }
]) {
	test(`${model}: the token attention matrix stands still and stays inside its column`, async ({ page }) => {
		await page.goto(`/?model=${model}`);
		await upToDate(page);
		const section = page.locator(`[data-section="${rows}"]`);
		const columnAttention = page.locator(`[data-section="${columns}"] [data-col="col_attention"] canvas`).first();
		const tokenMatrix = section.getByTestId('token-matrix');

		let first: Awaited<ReturnType<typeof boxIn>> | null = null;
		for (const row of PINS) {
			await pinInMatrix(columnAttention, row);
			await expect(tokenMatrix.locator('.headline')).toContainText(`Row ${row + 1}`);
			const box = await boxIn(tokenMatrix.locator('.matrix canvas'), section);
			if (first) expect(box, `pinned row ${row + 1}`).toEqual(first);
			first ??= box;
			const bands = await bandsBox(page);
			expect(await tokenMatrixBottom(tokenMatrix)).toBeLessThanOrEqual(bands.bottom + 1);
			expect(await fullyPainted(tokenMatrix.locator('.matrix canvas'))).toBe(true);
		}
	});
}

test("Kumo's last encoder layer: a cell is only a key, the note and its arrow stay inside the column", async ({ page }) => {
	await page.goto('/?model=kumo_tabular');
	await upToDate(page);
	const section = page.locator('[data-section="encoder"]');
	for (let i = 0; i < 3; i++) await section.getByRole('button', { name: 'Next layer' }).click();
	await expect(section.getByTestId('layer')).toHaveText('Layer 4 / 4');
	const tokenMatrix = section.getByTestId('token-matrix');
	const columnAttention = section.locator('[data-col="col_attention"] canvas').first();
	let first: Awaited<ReturnType<typeof boxIn>> | null = null;
	for (const row of PINS) {
		await pinInMatrix(columnAttention, row);
		await expect(tokenMatrix.getByTestId('token-matrix-note')).toBeVisible();
		const box = await boxIn(tokenMatrix.locator('.matrix canvas'), section);
		if (first) expect(box, `pinned row ${row + 1}`).toEqual(first);
		first ??= box;
		expect(await tokenMatrixBottom(tokenMatrix)).toBeLessThanOrEqual((await bandsBox(page)).bottom + 1);
	}
});

for (const model of ['tabpfn_v1', 'kumo_tabular', 'tabicl_v2_classifier', 'tabicl_v2_regressor']) {
	test(`${model}: the queries × keys matrices lie within the rows, wherever the pinned row is`, async ({ page }) => {
		await page.goto(`/?model=${model}`);
		await upToDate(page);
		const scores = page.locator('[data-section="layer"] [data-col="scores"] canvas').first();
		for (const row of PINS) {
			await pinInMatrix(scores, row);
			const bands = await bandsBox(page);
			const matrices = await page.evaluate(() =>
				['scores', 'probs', 'col_attention'].flatMap((id) =>
					[...document.querySelectorAll(`[data-col="${id}"] .matrix canvas, [data-col="${id}"] canvas`)].map((c) => {
						const r = c.getBoundingClientRect();
						return { id, top: r.top, bottom: r.bottom, height: r.height };
					})
				)
			);
			for (const m of matrices.filter((m) => m.height >= 100)) {
				expect(m.top, `${m.id}, pinned row ${row + 1}`).toBeGreaterThanOrEqual(bands.top - 1);
				expect(m.bottom, `${m.id}, pinned row ${row + 1}`).toBeLessThanOrEqual(bands.bottom + 1);
			}
		}
	});
}
