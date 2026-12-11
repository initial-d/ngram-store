"""Verify two shape-grid archives and print paired host/CUDA ratios."""

import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT.parents[1] / "examples/benchmark_gpu_pooling_shape.py"
ARMS = ("mmap_cuda", "mmap_host", "native_cuda", "native_staged", "native_fused")
SHAPES = {(b, k) for b in (1, 8, 32, 128) for k in (1, 8, 32, 128, 256)}
EXPECTED_TABLES = {
    "raw_sha256": "0a5b28a53caa5ff352713726f2da458bc0784fa0af4f4a24c4d5f20888d2ae0b",
    "native_sha256": "6aad6ffdc1eddfe46ccad1d8f1f0f645156f1d7a1173a330e2db3351fe268f85",
}


def quantile(samples, q):
    values = sorted(samples)
    position = (len(values) - 1) * q
    i, j = math.floor(position), math.ceil(position)
    return values[i] + (position - i) * (values[j] - values[i])


def read_grid(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        data = json.load(file)
    assert data["status"] == "passed" and data["release"] == "0.6.0"
    assert data["script_sha256"] == sha256(SCRIPT.read_bytes()).hexdigest()
    assert all(data["input"][key] == value for key, value in EXPECTED_TABLES.items())
    assert data["protocol"]["rounds"] == 5 and data["protocol"]["requests_per_round"] == 10
    assert data["protocol"]["warmups"] == 2 and data["protocol"]["chunk_rows"] == 4096
    dim = data["input"]["dim"]
    grid = {(cell["batch"], cell["rows_per_bag"]): cell for cell in data["cells"]}
    assert len(data["cells"]) == len(grid) and set(grid) == SHAPES
    for (batch, rows), cell in grid.items():
        assert len(cell["starts"]) == 10 and all(0 <= start < data["input"]["trace_ids"] for start in cell["starts"])
        arms = cell["arms"]
        assert set(arms) == set(ARMS)
        for name, stats in arms.items():
            samples = stats["samples_ms"]
            assert len(samples) == 50 and all(math.isfinite(t) and t > 0 for t in samples)
            assert math.isclose(stats["p50_ms"], quantile(samples, .50))
            assert math.isclose(stats["p95_ms"], quantile(samples, .95))
            payload = batch * dim * 4
            if name.endswith("_cuda"):
                payload = payload * rows + batch * 8
            assert stats["host_to_device_bytes"] == payload
        assert arms["native_fused"]["row_staging_bytes"] == 0
        assert arms["native_staged"]["row_staging_bytes"] == min(batch * rows, 4096) * dim * 4
    for path_name in ("means_byte_identical", "logits_byte_identical"):
        exact = sum(cell["arms"][arm][path_name] for cell in grid.values() for arm in ARMS)
        assert exact == len(grid) * len(ARMS)
        print(f"{path.name} {path_name}: {exact}/{len(grid) * len(ARMS)} cells")
    return data, grid


def main(paths):
    reference, first = read_grid(paths[0])
    replica, second = read_grid(paths[1])
    for key in ("input", "library_sha256", "release_script_sha256", "protocol"):
        assert reference[key] == replica[key]
    print("batch rows/bag | staged/raw CUDA p50 | fused/staged p50 | fused/staged p95")
    wins = 0
    reductions = []
    for shape in sorted(SHAPES):
        pair = [grid[shape] for grid in (first, second)]
        assert pair[0]["starts"] == pair[1]["starts"]
        staged = [c["arms"]["native_staged"]["p50_ms"] / c["arms"]["mmap_cuda"]["p50_ms"] for c in pair]
        fused = [c["arms"]["native_fused"]["p50_ms"] / c["arms"]["native_staged"]["p50_ms"] for c in pair]
        tail = [c["arms"]["native_fused"]["p95_ms"] / c["arms"]["native_staged"]["p95_ms"] for c in pair]
        reductions.extend(100 * (1 - ratio) for ratio in staged)
        wins += max(staged) < 1
        print(f"{shape[0]:5d} {shape[1]:8d} | {staged[0]:.3f} / {staged[1]:.3f} | "
              f"{fused[0]:.3f} / {fused[1]:.3f} | {tail[0]:.3f} / {tail[1]:.3f}")
    print(f"Native staged beat raw mmap/CUDA at p50 on both devices in {wins}/20 shapes.")
    print(f"Native staged p50 reduction across the grid: {min(reductions):.1f}–{max(reductions):.1f}%.")


if __name__ == "__main__":
    paths = [Path(arg) for arg in sys.argv[1:]] or [ROOT / f"run-{index}.json.gz" for index in (1, 2)]
    if len(paths) != 2:
        raise SystemExit("Pass both gzip timing reports.")
    main(paths)
