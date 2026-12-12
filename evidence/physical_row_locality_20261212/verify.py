"""Check the archived physical-placement controls and recompute summaries."""

import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean, median
import sys


ROOT = Path(__file__).resolve().parent
SCRIPT = ROOT.parents[1] / "examples/benchmark_physical_row_locality.py"
LAYOUTS = ("first", "random", "training_frequency")
SOURCE_SHA256 = "0a5b28a53caa5ff352713726f2da458bc0784fa0af4f4a24c4d5f20888d2ae0b"


def quantile(values, q):
    sampled = sorted(values)
    i = (len(sampled) - 1) * q
    lower, upper = math.floor(i), math.ceil(i)
    return sampled[lower] + (i - lower) * (sampled[upper] - sampled[lower])


def read_report(path):
    with gzip.open(path, "rt", encoding="utf-8") as file:
        data = json.load(file)
    assert data["status"] == "passed" and data["package"] == "0.6.0"
    assert data["script_sha256"] == sha256(SCRIPT.read_bytes()).hexdigest()
    assert data["base_table_sha256"] == SOURCE_SHA256 and data["input"]["heldout_documents"] == 128
    assert data["protocol"]["block_rows"] == 64 and data["protocol"]["cache_bytes"] == 4 << 20
    artifacts = data["artifacts"]
    assert set(artifacts) == {layout + "-" + codec for layout in LAYOUTS for codec in ("raw", "zlib")}
    assert len({table["artifact_bytes"] for key, table in artifacts.items() if key.endswith("-raw")}) == 1
    assert len({table["sha256"] for table in artifacts.values()}) == len(artifacts)
    for table in artifacts.values():
        assert table["reconstructed_sha256"] == SOURCE_SHA256 and table["unique_rows"] == 138980
        assert table["row_bytes"] == 512 and table["block_rows"] == 64 and table["forwarding"] == "explicit"
    assert set(data["timings"]) == {"1", "32"}
    for batch, result in data["timings"].items():
        assert result["all_row_bytes_identical"]
        assert len(result["rows_per_request"]) == 128 // int(batch)
        assert result["rounds"] == (4 if batch == "1" else 8)
        print(f"{path.name} batch {batch}")
        arms = result["arms"]
        assert set(arms) == set(artifacts) | {layout + "-zlib-cache" for layout in LAYOUTS}
        count = len(result["rows_per_request"]) * result["rounds"]
        expected_counters = ["last_block_reads", "last_decompressions", "last_compressed_bytes", "last_decoded_bytes"]
        assert result["counters"] == expected_counters
        for key, arm in arms.items():
            samples = arm["samples_us"]
            assert len(samples) == count and all(math.isfinite(value) and value > 0 for value in samples)
            assert math.isclose(arm["p50_us"], median(samples))
            assert math.isclose(arm["p95_us"], quantile(samples, .95))
            assert len(arm["work"]) == count and all(len(request) == 4 and min(request) >= 0 for request in arm["work"])
            work = [mean(column) for column in zip(*arm["work"])]
            assert all(math.isclose(a, b) for a, b in zip(work, arm["mean_work"]))
            if key.endswith("-raw"):
                assert work[1:] == [0, 0, 0]
            print(f"  {key:<26} p50/p95 {arm['p50_us']:8.1f}/{arm['p95_us']:8.1f} us  "
                  f"blocks {work[0]:8.1f}  decoded {work[3] / 1024:9.1f} KiB")
    return data


if __name__ == "__main__":
    paths = [Path(arg) for arg in sys.argv[1:]] or [ROOT / f"run-{index}.json.gz" for index in (1, 2)]
    if len(paths) != 2:
        raise SystemExit("Pass both gzip timing reports.")
    first, second = [read_report(path) for path in paths]
    for key in ("artifacts", "input", "library_sha256", "release_script_sha256"):
        assert first[key] == second[key]
    assert first["protocol"]["core"] != second["protocol"]["core"]
