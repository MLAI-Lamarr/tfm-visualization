import type { Tensors } from '#lib/types.ts';

export type Request =
	| { type: 'load'; id: number; baseUrl: string; chunks: string[]; model: string; hash: string; wasmPaths: string }
	| { type: 'run'; id: number; feeds: Tensors; fetches?: string[] };

export type Response =
	| { type: 'progress'; id: number; loaded: number; total: number }
	| { type: 'loaded'; id: number; fromCache: boolean }
	| { type: 'result'; id: number; outputs: Tensors; ms: number }
	| { type: 'error'; id: number; message: string };

/** A request without its id (the engine assigns it) */
export type RequestBody = WithoutId<Request>;
type WithoutId<T> = T extends unknown ? Omit<T, 'id'> : never;
