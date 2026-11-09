/**
 * Seeded random numbers, ported from tfm_viz/datasets/prng.py (mulberry32). The integer steps
 * are bit-identical to Python; the derived draws use the same operations in the same order.
 * prng.test.ts compares with tests/fixtures/datasets_golden.json.
 */
export class Rng {
	private state: number;

	constructor(seed: number) {
		this.state = seed >>> 0;
	}

	/** Uniform in [0, 1), a multiple of 2^-32 */
	next(): number {
		this.state = (this.state + 0x6d2b79f5) >>> 0;
		let t = this.state;
		t = Math.imul(t ^ (t >>> 15), t | 1);
		t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
		return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
	}

	uniform(low: number, high: number): number {
		return low + (high - low) * this.next();
	}

	/** Uniform integer in [low, high], both included */
	integer(low: number, high: number): number {
		return low + Math.floor(this.next() * (high - low + 1));
	}

	/** Box-Muller with two fresh draws (no cached second value) */
	normal(mean: number, std: number): number {
		const u1 = 1.0 - this.next();
		const u2 = this.next();
		return mean + std * Math.sqrt(-2.0 * Math.log(u1)) * Math.cos(2.0 * Math.PI * u2);
	}

	/** Uniform integer in [0, n) */
	below(n: number): number {
		return Math.floor(this.next() * n);
	}

	/** Fisher-Yates in place, from the front: item i swaps with a random one in [i, n) */
	shuffle<T>(items: T[]): T[] {
		for (let i = 0; i < items.length - 1; i++) {
			const j = i + this.below(items.length - i);
			[items[i], items[j]] = [items[j], items[i]];
		}
		return items;
	}
}
