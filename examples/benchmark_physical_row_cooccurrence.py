"""Replay a training-document co-occurrence layout against archived controls."""

import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform

from benchmark_physical_row_locality import (
    BLOCK_ROWS, CACHE_BYTES, NativeRows, __version__, bench, forwarding,
    load_release_script, np, pack_native, torch,
)


SIGNATURES = 4
SEED = 38957


def cooccurrence_order(documents, row_count):
    """Sort by four MinHash values of each physical row's training document set."""
    rng = np.random.default_rng(SEED)
    ranks = [rng.permutation(len(documents)) for _ in range(SIGNATURES)]
    signatures = np.full((SIGNATURES, row_count), len(documents), dtype=np.int64)
    for doc_id, rows in enumerate(documents):
        for signature, rank in zip(signatures, ranks):
            signature[rows] = np.minimum(signature[rows], rank[doc_id])
    return np.lexsort((np.arange(row_count), *signatures[::-1]))


def read_report(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-script", required=True, type=Path)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--baseline-dir", required=True, type=Path,
                        help="Output directory from benchmark_physical_row_locality.py")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--cores", type=int, nargs=2, required=True)
    args = parser.parse_args()
    if __version__ != "0.6.0" or len(set(args.cores)) != 2 or not set(args.cores) <= os.sched_getaffinity(0):
        parser.error("Use NGramStore 0.6.0 and two distinct allowed Linux CPU cores")
    os.environ.pop("MEFT_ROWS_LIBRARY", None)
    os.sched_setaffinity(0, {args.cores[0]})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    release = load_release_script(args.release_script)
    archived = read_report(args.baseline_dir / "run-1.json.gz")
    source = args.baseline_dir / "rows.f32"
    source_hash = release.file_hash(source)
    if source_hash != archived["base_table_sha256"]:
        raise ValueError("Frozen table does not match the recorded SHA-256")
    training, _, train_hash = release.subset(args.input_dir / "train.csv", release.TRAIN_PER_CLASS)
    heldout, _, test_hash = release.subset(args.input_dir / "test.csv", release.TEST_PER_CLASS)
    vocabulary = {}
    training_ids = [
        np.fromiter((vocabulary.setdefault(key, len(vocabulary)) for key in release.keys(doc)), np.int64)
        for doc in training
    ]
    documents = [
        np.fromiter((vocabulary[key] for key in release.keys(doc) if key in vocabulary), np.int64)
        for doc in heldout[::4]
    ]
    inputs = {
        "training_indices_sha256": train_hash, "heldout_indices_sha256": test_hash,
        "training_ids": sum(map(len, training_ids)), "heldout_documents": len(documents),
        "heldout_ids_sha256": sha256(np.concatenate(documents).astype("<i8").tobytes()).hexdigest(),
    }
    if inputs != archived["input"]:
        raise ValueError("Input trace does not match the recorded IDs")
    raw = np.memmap(source, mode="r", dtype="<f4", shape=(len(vocabulary), release.DIM))
    artifacts = dict(archived["artifacts"])
    paths = {name: args.baseline_dir / f"{name}.men" for name in artifacts}
    for name, path in paths.items():
        if release.file_hash(path) != artifacts[name]["sha256"]:
            raise ValueError(f"Archived artifact bytes changed: {name}")
    reference = paths["first-raw"]
    mapping = forwarding(reference, len(raw))
    physical, representatives = np.unique(mapping, return_index=True)
    np.testing.assert_array_equal(physical, np.arange(len(physical)))
    physical_documents = [np.unique(mapping[ids]) for ids in training_ids]
    order = cooccurrence_order(physical_documents, len(physical))
    aliases = np.ones(len(raw), dtype=bool)
    aliases[representatives] = False
    row_order = np.concatenate([representatives[order], np.flatnonzero(aliases)]).tolist()
    expected_map = np.empty_like(order)
    expected_map[order] = physical
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for codec in ("raw", "zlib"):
        name = f"training_cooccurrence-{codec}"
        path = args.output_dir / f"{name}.men"
        meta = pack_native(source, path, release.DIM * 4, block_rows=BLOCK_ROWS,
                           row_order=row_order, compress=codec == "zlib")
        np.testing.assert_array_equal(forwarding(path, len(raw)), expected_map[mapping])
        digest = sha256()
        with NativeRows(path, cache_bytes=0) as reader:
            library_hash = release.file_hash(Path(reader.lib._name))
            for start in range(0, len(raw), 4096):
                digest.update(reader.gather_array(np.arange(start, min(start + 4096, len(raw)))))
        if digest.hexdigest() != source_hash or library_hash != archived["library_sha256"]:
            raise ValueError("Reconstructed source bytes or native library changed")
        artifacts[name] = {**meta, "sha256": release.file_hash(path),
                           "reconstructed_sha256": digest.hexdigest()}
        paths[name] = path
        print(name, "bytes", path.stat().st_size, "compressed blocks", meta["compressed_blocks"], flush=True)
    for index, core in enumerate(args.cores, start=1):
        os.sched_setaffinity(0, {core})
        report = {
            "status": "passed", "package": __version__, "input": inputs,
            "script_sha256": release.file_hash(Path(__file__)),
            "release_script_sha256": release.file_hash(args.release_script),
            "base_table_sha256": source_hash, "library_sha256": library_hash, "artifacts": artifacts,
            "protocol": {"core": core, "block_rows": BLOCK_ROWS, "cache_bytes": CACHE_BYTES,
                         "layout": "training document MinHash", "signatures": SIGNATURES, "seed": SEED,
                         "timing_scope": "prepared IDs to host row bytes"},
            "environment": {"platform": platform.platform(), "python": platform.python_version(),
                            "numpy": np.__version__, "torch": torch.__version__},
            "timings": {},
        }
        for batch in (1, 32):
            run = bench(raw, paths, documents, batch)
            report["timings"][str(batch)] = run
            print(f"run {index} batch {batch}:",
                  {name: round(arm["p50_us"], 2) for name, arm in run["arms"].items()}, flush=True)
        with gzip.open(args.output_dir / f"run-{index}.json.gz", "wt", encoding="utf-8") as stream:
            json.dump(report, stream, allow_nan=False)


if __name__ == "__main__":
    main()
