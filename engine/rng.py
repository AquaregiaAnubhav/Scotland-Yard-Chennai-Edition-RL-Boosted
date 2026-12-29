"""Small, fast random numbers (SplitMix64) that work inside compiled code.

Each game owns one generator, so a game depends only on its seed, never on which core
played it or what else was running.
"""
import numpy as np

from engine.jit import njit


@njit
def _next(r):
    r[0] += np.uint64(0x9E3779B97F4A7C15)
    z = r[0]
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


@njit
def seeded(seed, stream=0):
    """A generator for `seed`. Different streams of one seed are unrelated."""
    r = np.empty(1, dtype=np.uint64)
    r[0] = np.uint64(seed)
    r[0] = _next(r) ^ (np.uint64(stream) * np.uint64(0xD1342543DE82EF95))
    r[0] = _next(r)
    return r


@njit
def uniform(r):
    """A number from 0 up to, but not including, 1."""
    return (_next(r) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit
def below(r, n):
    """A whole number from 0 to n - 1."""
    return int(uniform(r) * n)
