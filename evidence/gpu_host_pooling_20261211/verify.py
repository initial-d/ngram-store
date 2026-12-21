"""Recompute latency and transfer metrics from the four archived request traces."""

import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import sys


ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT.parents[1] / "examples/benchmark_gpu_host_pooling.py"
EXPECTED_TABLES = {
    "raw_sha256": "0a5b28a53caa5ff352713726f2da458bc0784fa0af4f4a24c4d5f20888d2ae0b",
    "native_sha256": "6aad6ffdc1eddfe46ccad1d8f1f0f645156f1d7a1173a330e2db3351fe268f85",
}


def quantile(values, fraction):
    rank = (len(values) - 1) * fraction
    low, high = math.floor(rank), math.ceil(rank)
    return values[low] + (rank - low) * (values[high] - values[low])


def verify(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        report = json.load(file)
    print(path.name)
    assert report["status"] == "passed" and report["release"] == "0.6.0"
    assert report["script_sha256"] == sha256(SCRIPT.read_bytes()).hexdigest()
    for field, value in EXPECTED_TABLES.items():
        assert report["model"][field] == value
    assert report["data"]["train_documents"] == 16384 and report["data"]["test_documents"] == 512
    assert report["protocol"]["rounds"] == 9 and report["protocol"]["warmup_passes"] == 2
    assert set(report["batches"]) == {"1", "32"}
    dim = report["model"]["dim"]
    for batch, result in report["batches"].items():
        size = int(batch)
        expected_count = 512 * 9 // size
        arms = result["arms"]
        assert len(result["snapshots"]) == 9
        assert len(arms) == 4
        reference = arms["mmap_cuda_pool"]
        starts = 512 // size
        assert reference["transfer_bytes"] == reference["transfer_bytes"][:starts] * 9
        assert reference["transfer_bytes"] == arms["native_cuda_pool"]["transfer_bytes"]
        assert all(b >= size * 8 and (b - size * 8) % (dim * 4) == 0 for b in reference["transfer_bytes"])
        assert result["accuracy"] > .25
        print(f"Batch {size}, {expected_count} timed calls per arm")
        for name, arm in arms.items():
            samples = sorted(arm["samples_ms"])
            assert len(samples) == expected_count and samples[0] > 0
            assert all(math.isfinite(sample) for sample in samples)
            assert math.isclose(arm["p50_ms"], quantile(samples, .50))
            assert math.isclose(arm["p95_ms"], quantile(samples, .95))
            assert math.isclose(arm["documents_per_second"], expected_count * size * 1000 / sum(samples))
            transfers = arm["transfer_bytes"]
            assert len(transfers) == expected_count and sum(transfers) == arm["total_host_to_device_bytes"]
            if name.endswith("_host_pool"):
                assert transfers == [size * dim * 4] * expected_count
            for kind in ("features", "logits"):
                assert arm[kind + "_byte_identical"] and arm[kind + "_max_abs"] == 0
            print(f"  {name:16} p50 {arm['p50_ms']:.3f} ms, p95 {arm['p95_ms']:.3f} ms, "
                  f"{arm['total_host_to_device_bytes'] / expected_count:,.0f} H2D bytes per call")
        host = arms["native_host_pool"]
        wins = sum(
            median(host["samples_ms"][i:i + starts]) < median(reference["samples_ms"][i:i + starts])
            for i in range(0, expected_count, starts)
        )
        reduction = 100 * (1 - host["p50_ms"] / reference["p50_ms"])
        ratio = reference["total_host_to_device_bytes"] / host["total_host_to_device_bytes"]
        print(f"  Native host vs raw CUDA: {reduction:.1f}% lower p50, {ratio:.1f}x fewer bytes, {wins}/9 rounds")


if __name__ == "__main__":
    paths = [Path(arg) for arg in sys.argv[1:]] or sorted(ROOT.glob("timings*.json.gz"))
    assert paths, "No timing archives found"
    for path in paths:
        verify(path)
