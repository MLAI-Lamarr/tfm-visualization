/**
 * Datasets kept in this browser's IndexedDB (never in the repo): imported CSV files (their text
 * and csv spec) and datasets made with the formula creator (their synthetic spec). Samples are
 * drawn again on load (spec.ts).
 */
import type { CsvSpec, StoredKind, SyntheticSpec } from '#lib/datasets/spec.ts';

interface StoredBase {
	id: string;
	/** ms since epoch; the dropdown lists them in this order */
	created: number;
}

export interface StoredImport extends StoredBase {
	kind: 'imported';
	fileName: string;
	text: string;
	spec: CsvSpec;
}

export interface StoredCreated extends StoredBase {
	kind: 'created';
	spec: SyntheticSpec;
}

export type StoredDataset = StoredImport | StoredCreated;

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

/** Records stored before the formula creator existed have no kind: they are imports */
const withKind = (record: StoredDataset): StoredDataset => ({ ...record, kind: record.kind ?? ('imported' as StoredKind) }) as StoredDataset;

export async function listStored(): Promise<StoredDataset[]> {
	const all = await run<StoredDataset[]>('readonly', (s) => s.getAll());
	return all.map(withKind).sort((a, b) => a.created - b.created);
}

export const getStored = (id: string) =>
	run<StoredDataset | undefined>('readonly', (s) => s.get(id)).then((r) => (r ? withKind(r) : undefined));
export const putStored = (record: StoredDataset) => run('readwrite', (s) => s.put(record)).then(() => undefined);
export const deleteStored = (id: string) => run('readwrite', (s) => s.delete(id)).then(() => undefined);
