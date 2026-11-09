/** Test helpers: the repo's shared fixtures (tests/fixtures/), read from disk by vitest. */
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

export const ROOT = fileURLToPath(new URL('../../../../', import.meta.url));
export const readText = (path: string) => readFileSync(ROOT + path, 'utf-8');
export const readJson = <T>(path: string): T => JSON.parse(readText(path));

/** null in the fixtures = NaN */
export const nullToNaN = (rows: (number | null)[][]) => rows.map((r) => r.map((v) => v ?? NaN));
export const nanToNull = (rows: number[][]) => rows.map((r) => r.map((v) => (Number.isNaN(v) ? null : v)));
