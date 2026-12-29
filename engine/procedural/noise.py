"""Vectorized 3D value/fBm noise and deterministic seed parsing."""

import hashlib
from typing import Tuple

import numpy as np


def parse_seed(raw: str) -> Tuple[int, str]:
    """Parse an integer or arbitrary text seed deterministically into (int_seed, display_label)."""
    cleaned = raw.strip()
    if not cleaned:
        return 4242, "4242"
    try:
        val = int(cleaned)
        seed_int = abs(val) & 0x7FFFFFFF
        if seed_int == 0:
            seed_int = 1
        return seed_int, str(val)
    except ValueError:
        digest = hashlib.blake2b(cleaned.encode("utf-8"), digest_size=4).digest()
        seed_int = (int.from_bytes(digest, "big") & 0x7FFFFFFF) or 1
        short = cleaned if len(cleaned) <= 14 else cleaned[:12] + ".."
        return seed_int, f'"{short}"'


class Noise3D:
    """Fast vectorized 3D quintic-interpolated value noise (fBm & ridged multifractal)."""

    def __init__(self, seed: int):
        rng = np.random.default_rng(seed)
        perm = rng.permutation(256).astype(np.int32)
        self.perm = np.concatenate([perm, perm])
        self.values = rng.uniform(-1.0, 1.0, size=256).astype(np.float32)

    def sample(self, x: np.ndarray, y: np.ndarray, z: np.ndarray) -> np.ndarray:
        xi = np.floor(x).astype(np.int32)
        yi = np.floor(y).astype(np.int32)
        zi = np.floor(z).astype(np.int32)

        xf = (x - xi).astype(np.float32)
        yf = (y - yi).astype(np.float32)
        zf = (z - zi).astype(np.float32)

        u = xf * xf * xf * (xf * (xf * 6.0 - 15.0) + 10.0)
        v = yf * yf * yf * (yf * (yf * 6.0 - 15.0) + 10.0)
        w = zf * zf * zf * (zf * (zf * 6.0 - 15.0) + 10.0)

        X = xi & 255
        Y = yi & 255
        Z = zi & 255
        p = self.perm
        vals = self.values

        def h(ix, iy, iz):
            return vals[p[p[p[ix] + iy] + iz] & 255]

        c000 = h(X, Y, Z)
        c100 = h(X + 1, Y, Z)
        c010 = h(X, Y + 1, Z)
        c110 = h(X + 1, Y + 1, Z)
        c001 = h(X, Y, Z + 1)
        c101 = h(X + 1, Y, Z + 1)
        c011 = h(X, Y + 1, Z + 1)
        c111 = h(X + 1, Y + 1, Z + 1)

        x00 = c000 + u * (c100 - c000)
        x10 = c010 + u * (c110 - c010)
        x01 = c001 + u * (c101 - c001)
        x11 = c011 + u * (c111 - c011)

        y0 = x00 + v * (x10 - x00)
        y1 = x01 + v * (x11 - x01)

        return y0 + w * (y1 - y0)

    def fbm(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        octaves: int = 4,
        freq: float = 1.0,
        lacunarity: float = 2.05,
        gain: float = 0.5,
    ) -> np.ndarray:
        total = np.zeros_like(x, dtype=np.float32)
        amp = 1.0
        norm = 0.0
        f = freq
        for _ in range(octaves):
            total += amp * self.sample(x * f, y * f, z * f)
            norm += amp
            amp *= gain
            f *= lacunarity
        return total / norm

    def ridged_fbm(
        self,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray,
        octaves: int = 4,
        freq: float = 2.2,
    ) -> np.ndarray:
        total = np.zeros_like(x, dtype=np.float32)
        amp = 1.0
        norm = 0.0
        f = freq
        for _ in range(octaves):
            n = 1.0 - np.abs(self.sample(x * f, y * f, z * f))
            total += amp * (n * n)
            norm += amp
            amp *= 0.48
            f *= 2.15
        return total / norm
