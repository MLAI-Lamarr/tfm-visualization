/**
 * Imported CSV datasets, kept in this browser's IndexedDB (never in the repo): the file text
 * and its spec. Samples are drawn again on load (spec.ts).
 */
import type { CsvSpec } from '#lib/datasets/spec.ts';

export interface StoredImport {
	id: string;
	fileName: string;
	text: string;
	spec: CsvSpec;
	/** ms since epoch; the dropdown lists imports in this order */
	created: number;
}

const DB = 'tfm-viz';
const STORE = 'imports';

function open(): Promise<IDBDatabase> {
	return new Promise((resolve, reject) => {
		const request = indexedDB.open(DB, 1);
		request.onupgradeneeded = () => request.result.createObjectStore(STORE, { keyPath: 'id' });
		request.onsuccess = () => resolve(request.result);
		request.onerror = () => reject(request.error);
	});
}

async function run<T>(mode: IDBTransactionMode, f: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
	const db = await open();
	try {
		return await new Promise<T>((resolve, reject) => {
			const request = f(db.transaction(STORE, mode).objectStore(STORE));
			request.onsuccess = () => resolve(request.result);
			request.onerror = () => reject(request.error);
		});
	} finally {
		db.close();
	}
}

export async function listImports(): Promise<StoredImport[]> {
	const all = await run<StoredImport[]>('readonly', (s) => s.getAll());
	return all.sort((a, b) => a.created - b.created);
}

export const getImport = (id: string) => run<StoredImport | undefined>('readonly', (s) => s.get(id));
export const putImport = (record: StoredImport) => run('readwrite', (s) => s.put(record)).then(() => undefined);
export const deleteImport = (id: string) => run('readwrite', (s) => s.delete(id)).then(() => undefined);
