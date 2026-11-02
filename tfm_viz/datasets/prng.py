"""Seeded random numbers for the web dataset presets, portable to TypeScript.

mulberry32 (32-bit state, 32-bit output): every operation is integer arithmetic modulo 2^32, so a
TypeScript port with Math.imul and `>>> 0` yields bit-identical draws. The derived draws below use
only + - * / floor (and log / sqrt / cos for `normal`), in this exact order; a port must keep it.
"""
import math

M32 = 0xFFFFFFFF


def _imul(a: int, b: int) -> int:
    return (a * b) & M32


class Rng:
    def __init__(self, seed: int):
        self.state = seed & M32

    def next(self) -> float:
        """Uniform in [0, 1), a multiple of 2^-32."""
        self.state = (self.state + 0x6D2B79F5) & M32
        t = self.state
        t = _imul(t ^ (t >> 15), t | 1)
        t ^= (t + _imul(t ^ (t >> 7), t | 61)) & M32
        return ((t ^ (t >> 14)) & M32) / 4294967296

    def uniform(self, low: float, high: float) -> float:
        return low + (high - low) * self.next()

    def integer(self, low: int, high: int) -> int:
        """Uniform integer in [low, high], both included."""
        return low + math.floor(self.next() * (high - low + 1))

    def normal(self, mean: float, std: float) -> float:
        """Box-Muller with two fresh draws (no cached second value)."""
        u1 = 1.0 - self.next()  # (0, 1]: log is finite
        u2 = self.next()
        return mean + std * math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    def below(self, n: int) -> int:
        """Uniform integer in [0, n)."""
        return math.floor(self.next() * n)

    def shuffle(self, items: list) -> list:
        """Fisher-Yates in place, from the front: item i swaps with a random one in [i, n)."""
        for i in range(len(items) - 1):
            j = i + self.below(len(items) - i)
            items[i], items[j] = items[j], items[i]
        return items
