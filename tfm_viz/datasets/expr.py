"""The expression language of synthetic dataset specs: a small math-style grammar with its own
parser (never Python eval), meant to be ported to TypeScript for the formula creator.

    or   := xor ("or" xor)*
    xor  := and ("xor" and)*
    and  := not ("and" not)*
    not  := "not" not | cmp
    cmp  := add (("<" | "<=" | ">" | ">=" | "==" | "!=") add)?
    add  := mul (("+" | "-") mul)*
    mul  := unary (("*" | "/") unary)*
    unary:= ("-" | "+") unary | pow
    pow  := atom ("^" unary)?           right-associative, binds tighter than unary minus: -x^2 = -(x^2)
    atom := number | "true" | "false" | constant | name | function "(" args ")" | "(" or ")"

Every value is a float (JavaScript numbers): comparisons and logic give 1.0 / 0.0, logic treats
any nonzero value as true. Math follows JavaScript: division by zero gives ±inf or NaN, log / sqrt of a
negative number NaN, overflow inf. Evaluation is strictly left to right, depth first, and never
short-circuits, so the random functions (normal, uniform, integer) draw in the same order in every
port, whatever the data.
"""
import math
import re
from collections.abc import Callable

from tfm_viz.datasets.prng import Rng

Env = dict[str, float]
Compiled = Callable[[Env, Rng], float]

KEYWORDS = {"and", "or", "xor", "not", "true", "false"}
CONSTANTS = {"pi": math.pi, "e": math.e}
COMPARISONS = {"<", "<=", ">", ">=", "==", "!="}
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
TOKEN = re.compile(r"\s*(?:(\d+\.?\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?)|([A-Za-z_][A-Za-z0-9_]*)|(<=|>=|==|!=|[-+*/^(),<>]))")


class ExprError(ValueError):
    """`code` and `position` (0-based, None for errors while evaluating) are what the shared cases
    in tests/fixtures/expr_cases.json compare with the TypeScript port."""

    def __init__(self, code: str, message: str, position: int | None = None):
        super().__init__(message if position is None else f"{message} (at character {position + 1})")
        self.code = code
        self.position = position


def _nan_safe(f: Callable[[float], float]) -> Callable[[float], float]:
    """A math function with JavaScript's results where Python raises."""
    def g(x: float) -> float:
        try:
            return f(x)
        except OverflowError:
            return math.inf
        except ValueError:
            return x if math.isnan(x) else math.nan
    return g


def _log(x: float) -> float:
    return -math.inf if x == 0 else math.nan if x < 0 else math.log(x)


def _rounding(f: Callable[[float], int]) -> Callable[[float], float]:
    return lambda x: x if math.isnan(x) or math.isinf(x) else float(f(x))


def div(a: float, b: float) -> float:
    if b != 0:
        return a / b
    if a == 0 or math.isnan(a) or math.isnan(b):
        return math.nan
    return math.copysign(math.inf, a) * math.copysign(1.0, b)


def power(a: float, b: float) -> float:
    if math.isnan(b) or (abs(a) == 1 and math.isinf(b)):
        return math.nan  # JavaScript: 1 ** NaN and (±1) ** ±inf are NaN
    try:
        return math.pow(a, b)
    except OverflowError:
        return math.inf if a > 0 or float(b).is_integer() and b % 2 == 0 else -math.inf
    except (ValueError, ZeroDivisionError):
        return math.inf if a == 0 else math.nan


def _extreme(pick: Callable[..., float]) -> Callable[..., float]:
    return lambda *xs: math.nan if any(math.isnan(x) for x in xs) else float(pick(xs))


def bin_index(value: float, *edges: float) -> float:
    """The number of edges <= value (numpy.digitize): bin(v, a, b) is 0 below a, 1 in [a, b), 2 from b."""
    if any(b <= a for a, b in zip(edges, edges[1:])):
        raise ExprError("bin_edges", f"bin: edges must increase, got {list(edges)}")
    if math.isnan(value):
        return math.nan
    return float(sum(value >= e for e in edges))


def _integer(rng: Rng, low: float, high: float) -> float:
    if not (float(low).is_integer() and float(high).is_integer()) or high < low:
        raise ExprError("bad_integer", f"integer({low}, {high}): bounds must be integers with low <= high")
    return float(rng.integer(int(low), int(high)))


def _check_range(name: str, low: float, high: float) -> None:
    if not high >= low:
        raise ExprError("bad_range", f"{name}({low}, {high}): needs low <= high")


def _uniform(rng: Rng, low: float, high: float) -> float:
    _check_range("uniform", low, high)
    return rng.uniform(low, high)


def _normal(rng: Rng, mean: float, std: float) -> float:
    if not std >= 0:
        raise ExprError("bad_std", f"normal({mean}, {std}): std must be >= 0")
    return rng.normal(mean, std)


# name -> (min args, max args or None = any, function); random functions take the rng first
FUNCTIONS: dict[str, tuple[int, int | None, Callable[..., float]]] = {
    "abs": (1, 1, abs),
    "sqrt": (1, 1, lambda x: math.nan if x < 0 else math.sqrt(x)),
    "exp": (1, 1, _nan_safe(math.exp)),
    "log": (1, 1, _log),
    "sin": (1, 1, _nan_safe(math.sin)),
    "cos": (1, 1, _nan_safe(math.cos)),
    "tan": (1, 1, _nan_safe(math.tan)),
    "floor": (1, 1, _rounding(math.floor)),
    "ceil": (1, 1, _rounding(math.ceil)),
    "min": (2, None, _extreme(min)),
    "max": (2, None, _extreme(max)),
    "bin": (2, None, bin_index),
}
RANDOM: dict[str, Callable[..., float]] = {"normal": _normal, "uniform": _uniform, "integer": _integer}
RESERVED = KEYWORDS | set(CONSTANTS) | set(FUNCTIONS) | set(RANDOM)

BINARY: dict[str, Callable[[float, float], float]] = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "/": div,
    "^": power,
    "<": lambda a, b: float(a < b),
    "<=": lambda a, b: float(a <= b),
    ">": lambda a, b: float(a > b),
    ">=": lambda a, b: float(a >= b),
    "==": lambda a, b: float(a == b),
    "!=": lambda a, b: float(a != b),
    "and": lambda a, b: float(a != 0 and b != 0),
    "or": lambda a, b: float(a != 0 or b != 0),
    "xor": lambda a, b: float((a != 0) != (b != 0)),
}


def tokenize(source: str) -> list[tuple[str, str, int]]:
    """(kind, text, position) with kind number / name / op, then ("end", "", len)."""
    tokens, pos = [], 0
    while pos < len(source):
        if source[pos:].strip() == "":
            break
        match = TOKEN.match(source, pos)
        if not match:
            start = len(source) - len(source[pos:].lstrip())
            raise ExprError("unexpected_char", f"unexpected character {source[start]!r}", start)
        number, name, op = match.groups()
        start = match.start(match.lastindex)
        tokens.append(("number" if number else "name" if name else "op", number or name or op, start))
        pos = match.end()
    tokens.append(("end", "", len(source)))
    return tokens


class _Parser:
    def __init__(self, source: str, variables: set[str]):
        self.tokens = tokenize(source)
        self.i = 0
        self.variables = variables
        self.used: set[str] = set()

    def peek(self) -> tuple[str, str, int]:
        return self.tokens[self.i]

    def take(self) -> tuple[str, str, int]:
        token = self.tokens[self.i]
        self.i += 1
        return token

    def expect(self, text: str) -> None:
        kind, got, pos = self.take()
        if got != text or kind == "number":
            raise ExprError("expected", f"expected {text!r}, got {got or 'the end'!r}", pos)

    def at(self, *texts: str) -> bool:
        kind, text, _ = self.peek()
        return kind in ("op", "name") and text in texts

    def binary_chain(self, ops: tuple[str, ...], operand: Callable[[], Compiled]) -> Compiled:
        left = operand()
        while self.at(*ops):
            f = BINARY[self.take()[1]]
            right = operand()
            left = (lambda f, l, r: lambda env, rng: f(l(env, rng), r(env, rng)))(f, left, right)
        return left

    def parse(self) -> Compiled:
        result = self.or_()
        kind, text, pos = self.peek()
        if kind != "end":
            raise ExprError("unexpected", f"unexpected {text!r}", pos)
        return result

    def or_(self) -> Compiled:
        return self.binary_chain(("or",), self.xor_)

    def xor_(self) -> Compiled:
        return self.binary_chain(("xor",), self.and_)

    def and_(self) -> Compiled:
        return self.binary_chain(("and",), self.not_)

    def not_(self) -> Compiled:
        if self.at("not"):
            self.take()
            inner = self.not_()
            return lambda env, rng: float(inner(env, rng) == 0)
        return self.cmp()

    def cmp(self) -> Compiled:
        left = self.add()
        if self.at(*COMPARISONS):
            f = BINARY[self.take()[1]]
            right = self.add()
            if self.at(*COMPARISONS):
                raise ExprError("chained_comparison", "comparisons don't chain; use 'and'", self.peek()[2])
            return lambda env, rng: f(left(env, rng), right(env, rng))
        return left

    def add(self) -> Compiled:
        return self.binary_chain(("+", "-"), self.mul)

    def mul(self) -> Compiled:
        return self.binary_chain(("*", "/"), self.unary)

    def unary(self) -> Compiled:
        if self.at("-", "+"):
            sign = self.take()[1]
            inner = self.unary()
            return (lambda env, rng: -inner(env, rng)) if sign == "-" else inner
        return self.pow()

    def pow(self) -> Compiled:
        base = self.atom()
        if self.at("^"):
            self.take()
            exponent = self.unary()
            return lambda env, rng: power(base(env, rng), exponent(env, rng))
        return base

    def atom(self) -> Compiled:
        kind, text, pos = self.take()
        if kind == "number":
            value = float(text)
            return lambda env, rng: value
        if kind == "op" and text == "(":
            inner = self.or_()
            self.expect(")")
            return inner
        if kind != "name":
            raise ExprError("unexpected", f"unexpected {text or 'end'!r}", pos)
        if text in ("true", "false"):
            value = float(text == "true")
            return lambda env, rng: value
        if text in CONSTANTS:
            value = CONSTANTS[text]
            return lambda env, rng: value
        if text in FUNCTIONS or text in RANDOM:
            return self.call(text, pos)
        if text in KEYWORDS:
            raise ExprError("unexpected", f"unexpected {text!r}", pos)
        if text not in self.variables:
            known = ", ".join(sorted(self.variables)) or "none"
            raise ExprError("unknown_name", f"unknown name {text!r} (known: {known})", pos)
        self.used.add(text)
        return lambda env, rng: env[text]

    def call(self, name: str, pos: int) -> Compiled:
        if not self.at("("):
            raise ExprError("not_called", f"{name} is a function: write {name}(...)", pos)
        self.take()
        args: list[Compiled] = []
        if not self.at(")"):
            args.append(self.or_())
            while self.at(","):
                self.take()
                args.append(self.or_())
        self.expect(")")
        if name in RANDOM:
            low = high = 2
        else:
            low, high, _ = FUNCTIONS[name]
        if len(args) < low or (high is not None and len(args) > high):
            wanted = f"{low}" if low == high else f"at least {low}" if high is None else f"{low} to {high}"
            raise ExprError("arity", f"{name} takes {wanted} arguments, got {len(args)}", pos)
        if name in RANDOM:
            draw = RANDOM[name]
            return lambda env, rng: draw(rng, *[a(env, rng) for a in args])
        f = FUNCTIONS[name][2]
        return lambda env, rng: float(f(*[a(env, rng) for a in args]))


class Expression:
    """A parsed expression over the given variable names."""

    def __init__(self, source: str, variables: list[str] | set[str] = ()):
        parser = _Parser(source, set(variables))
        self.source = source
        self.compiled = parser.parse()
        self.variables = parser.used

    def __call__(self, env: Env, rng: Rng) -> float:
        return self.compiled(env, rng)


def valid_name(name: str) -> bool:
    return bool(NAME.fullmatch(name)) and name not in RESERVED
