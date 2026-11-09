/**
 * The expression language of synthetic dataset specs, ported from tfm_viz/datasets/expr.py (the
 * grammar and the JavaScript float semantics are described there). Evaluation is left to right,
 * depth first and never short-circuits, so random draws happen in the same order as in Python.
 * expr.test.ts runs the shared cases in tests/fixtures/expr_cases.json.
 */
import type { Rng } from '#lib/datasets/prng.ts';

export type Env = Record<string, number>;
type Compiled = (env: Env, rng: Rng) => number;

const KEYWORDS = new Set(['and', 'or', 'xor', 'not', 'true', 'false']);
const CONSTANTS: Record<string, number> = { pi: Math.PI, e: Math.E };
const COMPARISONS = new Set(['<', '<=', '>', '>=', '==', '!=']);
const NAME = /^[A-Za-z_][A-Za-z0-9_]*$/;
const TOKEN =
	/\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|(<=|>=|==|!=|[-+*/^(),<>]))/y;

/** `code` and `position` (0-based, null while evaluating) match Python's ExprError */
export class ExprError extends Error {
	constructor(
		readonly code: string,
		message: string,
		readonly position: number | null = null
	) {
		super(position === null ? message : `${message} (at character ${position + 1})`);
	}
}

const truth = (x: number) => x !== 0;
const bool = (b: boolean) => (b ? 1 : 0);

function power(a: number, b: number): number {
	return a ** b; // JavaScript semantics: what the Python side imitates
}

function extreme(pick: (...xs: number[]) => number) {
	return (...xs: number[]) => (xs.some(Number.isNaN) ? NaN : pick(...xs));
}

function binIndex(value: number, ...edges: number[]): number {
	for (let i = 1; i < edges.length; i++) {
		if (!(edges[i] > edges[i - 1])) throw new ExprError('bin_edges', `bin: edges must increase, got [${edges.join(', ')}]`);
	}
	if (Number.isNaN(value)) return NaN;
	return edges.filter((e) => value >= e).length;
}

const FUNCTIONS: Record<string, [number, number | null, (...xs: number[]) => number]> = {
	abs: [1, 1, Math.abs],
	sqrt: [1, 1, Math.sqrt],
	exp: [1, 1, Math.exp],
	log: [1, 1, Math.log],
	sin: [1, 1, Math.sin],
	cos: [1, 1, Math.cos],
	tan: [1, 1, Math.tan],
	floor: [1, 1, Math.floor],
	ceil: [1, 1, Math.ceil],
	min: [2, null, extreme(Math.min)],
	max: [2, null, extreme(Math.max)],
	bin: [2, null, binIndex]
};

const RANDOM: Record<string, (rng: Rng, a: number, b: number) => number> = {
	normal: (rng, mean, std) => {
		if (!(std >= 0)) throw new ExprError('bad_std', `normal(${mean}, ${std}): std must be >= 0`);
		return rng.normal(mean, std);
	},
	uniform: (rng, low, high) => {
		if (!(high >= low)) throw new ExprError('bad_range', `uniform(${low}, ${high}): needs low <= high`);
		return rng.uniform(low, high);
	},
	integer: (rng, low, high) => {
		if (!(Number.isInteger(low) && Number.isInteger(high)) || high < low) {
			throw new ExprError('bad_integer', `integer(${low}, ${high}): bounds must be integers with low <= high`);
		}
		return rng.integer(low, high);
	}
};

/** Names a feature may not have */
export const RESERVED = new Set([...KEYWORDS, ...Object.keys(CONSTANTS), ...Object.keys(FUNCTIONS), ...Object.keys(RANDOM)]);
export const validName = (name: string) => NAME.test(name) && !RESERVED.has(name);

const BINARY: Record<string, (a: number, b: number) => number> = {
	'+': (a, b) => a + b,
	'-': (a, b) => a - b,
	'*': (a, b) => a * b,
	'/': (a, b) => a / b,
	'^': power,
	'<': (a, b) => bool(a < b),
	'<=': (a, b) => bool(a <= b),
	'>': (a, b) => bool(a > b),
	'>=': (a, b) => bool(a >= b),
	'==': (a, b) => bool(a === b),
	'!=': (a, b) => bool(a !== b),
	and: (a, b) => bool(truth(a) && truth(b)),
	or: (a, b) => bool(truth(a) || truth(b)),
	xor: (a, b) => bool(truth(a) !== truth(b))
};

type Kind = 'number' | 'name' | 'op' | 'end';
type Token = { kind: Kind; text: string; pos: number };
/** a parsed node: its function, and whether its value is a truth value (comparison or logic) */
type Node = { f: Compiled; boolean: boolean };

export function tokenize(source: string): Token[] {
	const tokens: Token[] = [];
	let pos = 0;
	while (pos < source.length) {
		if (source.slice(pos).trim() === '') break;
		TOKEN.lastIndex = pos;
		const match = TOKEN.exec(source);
		if (!match) {
			const start = source.length - source.slice(pos).trimStart().length;
			throw new ExprError('unexpected_char', `unexpected character '${source[start]}'`, start);
		}
		const [whole, number, name, op] = match;
		const text = number ?? name ?? op;
		tokens.push({ kind: number ? 'number' : name ? 'name' : 'op', text, pos: match.index + whole.length - text.length });
		pos = TOKEN.lastIndex;
	}
	tokens.push({ kind: 'end', text: '', pos: source.length });
	return tokens;
}

class Parser {
	private i = 0;
	readonly used = new Set<string>();
	private tokens: Token[];

	constructor(
		source: string,
		private variables: Set<string>
	) {
		this.tokens = tokenize(source);
	}

	private peek = () => this.tokens[this.i];
	private take = () => this.tokens[this.i++];

	private at(...texts: string[]): boolean {
		const { kind, text } = this.peek();
		return (kind === 'op' || kind === 'name') && texts.includes(text);
	}

	private expect(text: string) {
		const token = this.take();
		if (token.text !== text || token.kind === 'number') {
			throw new ExprError('expected', `expected '${text}', got '${token.text || 'the end'}'`, token.pos);
		}
	}

	private chain(ops: string[], operand: () => Node, boolean: boolean): Node {
		let left = operand();
		while (this.at(...ops)) {
			const f = BINARY[this.take().text];
			const right = operand();
			const l = left.f;
			left = { f: (env, rng) => f(l(env, rng), right.f(env, rng)), boolean };
		}
		return left;
	}

	parse(): Node {
		const result = this.or();
		const { kind, text, pos } = this.peek();
		if (kind !== 'end') throw new ExprError('unexpected', `unexpected '${text}'`, pos);
		return result;
	}

	private or = (): Node => this.chain(['or'], this.xor, true);
	private xor = (): Node => this.chain(['xor'], this.and, true);
	private and = (): Node => this.chain(['and'], this.not, true);

	private not = (): Node => {
		if (this.at('not')) {
			this.take();
			const inner = this.not();
			return { f: (env, rng) => bool(inner.f(env, rng) === 0), boolean: true };
		}
		return this.cmp();
	};

	private cmp(): Node {
		const left = this.add();
		if (this.at(...COMPARISONS)) {
			const f = BINARY[this.take().text];
			const right = this.add();
			if (this.at(...COMPARISONS)) {
				throw new ExprError('chained_comparison', "comparisons don't chain; use 'and'", this.peek().pos);
			}
			return { f: (env, rng) => f(left.f(env, rng), right.f(env, rng)), boolean: true };
		}
		return left;
	}

	private add = (): Node => this.chain(['+', '-'], this.mul, false);
	private mul = (): Node => this.chain(['*', '/'], this.unary, false);

	private unary = (): Node => {
		if (this.at('-', '+')) {
			const sign = this.take().text;
			const inner = this.unary();
			return sign === '-' ? { f: (env, rng) => -inner.f(env, rng), boolean: false } : inner;
		}
		return this.pow();
	};

	private pow(): Node {
		const base = this.atom();
		if (this.at('^')) {
			this.take();
			const exponent = this.unary();
			return { f: (env, rng) => power(base.f(env, rng), exponent.f(env, rng)), boolean: false };
		}
		return base;
	}

	private atom(): Node {
		const { kind, text, pos } = this.take();
		if (kind === 'number') {
			const value = Number(text);
			return { f: () => value, boolean: false };
		}
		if (kind === 'op' && text === '(') {
			const inner = this.or();
			this.expect(')');
			return inner;
		}
		if (kind !== 'name') throw new ExprError('unexpected', `unexpected '${text || 'end'}'`, pos);
		if (text === 'true' || text === 'false') {
			const value = bool(text === 'true');
			return { f: () => value, boolean: true };
		}
		if (text in CONSTANTS) {
			const value = CONSTANTS[text];
			return { f: () => value, boolean: false };
		}
		if (text in FUNCTIONS || text in RANDOM) return this.call(text, pos);
		if (KEYWORDS.has(text)) throw new ExprError('unexpected', `unexpected '${text}'`, pos);
		if (!this.variables.has(text)) {
			const known = [...this.variables].sort().join(', ') || 'none';
			throw new ExprError('unknown_name', `unknown name '${text}' (known: ${known})`, pos);
		}
		this.used.add(text);
		return { f: (env) => env[text], boolean: false };
	}

	private call(name: string, pos: number): Node {
		if (!this.at('(')) throw new ExprError('not_called', `${name} is a function: write ${name}(...)`, pos);
		this.take();
		const args: Node[] = [];
		if (!this.at(')')) {
			args.push(this.or());
			while (this.at(',')) {
				this.take();
				args.push(this.or());
			}
		}
		this.expect(')');
		const [low, high] = name in RANDOM ? [2, 2] : FUNCTIONS[name];
		if (args.length < low || (high !== null && args.length > high)) {
			const wanted = low === high ? `${low}` : high === null ? `at least ${low}` : `${low} to ${high}`;
			throw new ExprError('arity', `${name} takes ${wanted} arguments, got ${args.length}`, pos);
		}
		if (name in RANDOM) {
			const draw = RANDOM[name];
			return { f: (env, rng) => draw(rng, ...(args.map((a) => a.f(env, rng)) as [number, number])), boolean: false };
		}
		const f = FUNCTIONS[name][2];
		return { f: (env, rng) => f(...args.map((a) => a.f(env, rng))), boolean: false };
	}
}

/** A parsed expression over the given variable names; throws ExprError */
export class Expression {
	readonly variables: Set<string>;
	/** whether its value is a truth value (a comparison or logic at the top): classes false / true */
	readonly boolean: boolean;
	private compiled: Compiled;

	constructor(
		readonly source: string,
		variables: Iterable<string> = []
	) {
		const parser = new Parser(source, new Set(variables));
		const node = parser.parse();
		this.compiled = node.f;
		this.boolean = node.boolean;
		this.variables = parser.used;
	}

	evaluate(env: Env, rng: Rng): number {
		return this.compiled(env, rng);
	}
}
