from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "src/NoorRay/Render/Wavefront/BlueNoiseTable.h"
SIZE = 64
SLICES = 64
SIGMA_SPACE = 1.9
SIGMA_TIME = 1.9
INITIAL_FRACTION = 0.1


def toroidal_distance(n):
    d = np.arange(n)
    return np.minimum(d, n - d).astype(np.float64)


def make_kernels():
    d = toroidal_distance(SIZE)
    space = np.exp(-(d[:, None] ** 2 + d[None, :] ** 2) / (2.0 * SIGMA_SPACE**2))
    time = np.exp(-(toroidal_distance(SLICES) ** 2) / (2.0 * SIGMA_TIME**2))
    return space, time


class Energy:
    def __init__(self):
        self.space, self.time = make_kernels()
        self.value = np.zeros((SLICES, SIZE, SIZE))

    def add(self, index, sign):
        t, y, x = np.unravel_index(index, self.value.shape)
        self.value[t] += sign * np.roll(np.roll(self.space, y, 0), x, 1)
        self.value[:, y, x] += sign * np.roll(self.time, t)


def tightest_cluster(energy, ones):
    return int(np.argmax(np.where(ones, energy.value, -np.inf)))


def largest_void(energy, ones):
    return int(np.argmin(np.where(ones, np.inf, energy.value)))


def initial_pattern(rng):
    count = SLICES * SIZE * SIZE
    ones = np.zeros((SLICES, SIZE, SIZE), dtype=bool)
    flat = ones.reshape(-1)
    flat[rng.choice(count, int(count * INITIAL_FRACTION), replace=False)] = True
    energy = Energy()
    for index in np.flatnonzero(flat):
        energy.add(index, 1.0)
    while True:
        cluster = tightest_cluster(energy, ones)
        flat[cluster] = False
        energy.add(cluster, -1.0)
        void = largest_void(energy, ones)
        flat[void] = True
        energy.add(void, 1.0)
        if void == cluster:
            return ones


def rank_texels(rng):
    count = SLICES * SIZE * SIZE
    initial = initial_pattern(rng)
    ranks = np.zeros(count, dtype=np.int64)
    ones = initial.copy()
    flat = ones.reshape(-1)
    energy = Energy()
    for index in np.flatnonzero(flat):
        energy.add(index, 1.0)
    for rank in range(int(flat.sum()) - 1, -1, -1):
        cluster = tightest_cluster(energy, ones)
        ranks[cluster] = rank
        flat[cluster] = False
        energy.add(cluster, -1.0)
    ones = initial.copy()
    flat = ones.reshape(-1)
    energy = Energy()
    for index in np.flatnonzero(flat):
        energy.add(index, 1.0)
    for rank in range(int(flat.sum()), count):
        void = largest_void(energy, ones)
        ranks[void] = rank
        flat[void] = True
        energy.add(void, 1.0)
    return ranks.reshape(SLICES, SIZE, SIZE)


def uniform_slices(ranks):
    values = np.zeros(ranks.shape, dtype=np.uint32)
    for t in range(SLICES):
        order = np.argsort(ranks[t].reshape(-1), kind="stable")
        slice_values = np.zeros(SIZE * SIZE, dtype=np.uint32)
        slice_values[order] = np.arange(SIZE * SIZE) * 256 // (SIZE * SIZE)
        values[t] = slice_values.reshape(SIZE, SIZE)
    return values


def write_header(values):
    words = values.reshape(-1, 4).astype(np.uint32)
    packed = words[:, 0] | words[:, 1] << 8 | words[:, 2] << 16 | words[:, 3] << 24
    lines = []
    for start in range(0, len(packed), 12):
        lines.append("    " + ", ".join(f"0x{int(word):08x}u" for word in packed[start : start + 12]) + ",")
    text = (
        "#pragma once\n\n"
        "#include <array>\n#include <cstdint>\n\n"
        "namespace NoorRay::Render {\n\n"
        f"inline constexpr std::uint32_t blueNoiseSize = {SIZE};\n"
        f"inline constexpr std::uint32_t blueNoiseSlices = {SLICES};\n\n"
        "//! Spatiotemporal blue noise (STBN, tools/generate_blue_noise.py): void and cluster with a spatial and a temporal Gaussian, one byte per texel, four texels per word, the x axis fastest, then y, then the slice.\n"
        f"inline constexpr std::array<std::uint32_t, {len(packed)}> blueNoiseTable = {{\n" + "\n".join(lines) + "\n};\n\n"
        "}\n"
    )
    OUTPUT.write_text(text)


def main():
    rng = np.random.default_rng(0x57B7)
    values = uniform_slices(rank_texels(rng))
    write_header(values)


if __name__ == "__main__":
    main()
