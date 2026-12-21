"""Verify the installed NGramStore quick start using a three-row fixture."""

import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
from struct import pack
import subprocess
import sys
from tempfile import TemporaryDirectory

from ngram_store import NativeRows, __version__, pack_native


def check_bags(root):
    import numpy as np

    rows = np.array([[1, 2], [3, 4], [5, 6]], dtype="<f4")
    weights = np.array([0.5, -2, 1], dtype="<f4")
    storage = {
        "float32": (rows, weights),
        "float16": (rows.astype("<f2"), weights.astype("<f2")),
        "bfloat16": tuple((array.view("<u4") >> 16).astype("<u2") for array in (rows, weights)),
    }
    for dtype, (stored_rows, stored_weights) in storage.items():
        source, table = root / dtype, root / f"{dtype}.men"
        stored_rows.tofile(source)
        pack_native(source, table, stored_rows.shape[1] * stored_rows.itemsize,
                    deduplicate=False, compress=False)
        for fused in (False, True):
            with NativeRows(table, raw_bag_fusion=fused) as memory:
                ids, offsets = [2, 0, 2], [0, 2, 2, 3]
                means = memory.embedding_bag_array(ids, offsets, dtype=dtype, mode="mean")
                np.testing.assert_array_equal(means, [[3, 4], [0, 0], [5, 6]])
                sums = memory.embedding_bag_array(ids, offsets, dtype=dtype,
                                                  per_sample_weights=stored_weights)
                np.testing.assert_array_equal(sums, [[0.5, -1], [0, 0], [5, 6]])
                assert (memory.last_bag_staging_bytes == 0) == fused
    return {"numpy": np.__version__, "formats": list(storage),
            "operations": ["mean", "weighted sum"], "raw_modes": ["staged", "fused"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bags", action="store_true", help="Also check NumPy native pooling.")
    args = parser.parse_args()
    os.environ.pop("MEFT_ROWS_LIBRARY", None)
    assert __version__ == version("ngram-store")
    report = {"version": __version__, "python": platform.python_version(),
              "platform": platform.platform(), "machine": platform.machine()}
    if os.path.isfile("/etc/os-release"):
        report["os"] = platform.freedesktop_os_release()["PRETTY_NAME"]
    if "CS_GNU_LIBC_VERSION" in os.confstr_names:
        report["libc"] = os.confstr("CS_GNU_LIBC_VERSION")

    with TemporaryDirectory(prefix="ngram-store-quickstart-") as directory:
        root = Path(directory)
        (root / "vectors.f32").write_bytes(pack("<6f", 1, 2, 3, 4, 5, 6))

        def cli(*args):
            result = subprocess.run([sys.executable, "-m", "ngram_store", *args],
                                    cwd=root, check=True, capture_output=True, text=True)
            return json.loads(result.stdout)

        packed = cli("pack", "--input", "vectors.f32", "--dim", "2", "--output", "memory.native")
        metadata = cli("inspect", "--store", "memory.native")
        assert metadata == packed and metadata["shape"] == [3, 2]
        assert metadata["source_sha256"] == metadata["reconstructed_sha256"]
        query = cli("query", "--store", "memory.native", "--ids", "2", "0", "2")
        assert query == {"ids": [2, 0, 2], "original_bytes_preserved": True,
                         "vectors": [[5, 6], [1, 2], [5, 6]]}
        with NativeRows(root / "memory.native/table.men") as memory:
            assert memory.rows(query["ids"]) == pack("<6f", 5, 6, 1, 2, 5, 6)
        report["query"] = query
        if args.bags:
            report["bags"] = check_bags(root)

    assert "torch" not in sys.modules
    assert args.bags or "numpy" not in sys.modules
    report.update(status="passed", numpy_loaded="numpy" in sys.modules, torch_loaded=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
