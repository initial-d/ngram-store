"""Measure lossless row placement on a frozen AG News table."""

import argparse
from contextlib import ExitStack
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import struct
import time

from benchmark_gpu_host_pooling import load_release_script, np, torch
from ngram_store import NativeRows, __version__, pack_native


LAYOUTS = ("first", "random", "training_frequency")
BLOCK_ROWS = 64
CACHE_BYTES = 4 << 20
RANDOM_SEED = 38957


def forwarding(path, count):
    """Read the explicit original-ID map of MEFTNAT1 v1."""
    with path.open("rb") as stream:
        magic, version = struct.unpack("<8sQ", stream.read(16))
    if (magic, version) != (b"MEFTNAT1", 1):
        raise ValueError("Expected native v1 with explicit forwarding")
    return np.fromfile(path, dtype="<u8", count=count, offset=56).astype(np.int64)


def build_layouts(release, root, source, raw, training, vocabulary):
    reference = root / "first-raw.men"
    width = raw.shape[1] * 4
    first_meta = pack_native(source, reference, width, block_rows=BLOCK_ROWS, compress=False)
    mapping = forwarding(reference, len(raw))
    physical, representatives = np.unique(mapping, return_index=True)
    if not np.array_equal(physical, np.arange(first_meta["unique_rows"])):
        raise ValueError("Unexpected reference forwarding")
    is_alias = np.ones(len(raw), dtype=bool)
    is_alias[representatives] = False
    aliases = np.flatnonzero(is_alias)
    training_ids = np.fromiter((vocabulary[key] for doc in training for key in release.keys(doc)), np.int64)
    frequencies = np.bincount(mapping[training_ids], minlength=len(physical)).astype(np.int64)
    orders = {"first": physical,
              "random": np.random.default_rng(RANDOM_SEED).permutation(physical),
              "training_frequency": np.argsort(-frequencies, kind="stable")}
    artifacts = {}
    source_hash = release.file_hash(source)
    for layout, order in orders.items():
        row_order = None if layout == "first" else np.concatenate([representatives[order], aliases]).tolist()
        for codec in ("raw", "zlib"):
            path = root / f"{layout}-{codec}.men"
            meta = first_meta if path == reference else pack_native(
                source, path, width, block_rows=BLOCK_ROWS, row_order=row_order, compress=codec == "zlib")
            expected_map = np.empty_like(order)
            expected_map[order] = np.arange(len(order))
            np.testing.assert_array_equal(forwarding(path, len(raw)), expected_map[mapping])
            digest = sha256()
            with NativeRows(path, cache_bytes=0) as reader:
                for start in range(0, len(raw), 4096):
                    digest.update(reader.gather_array(np.arange(start, min(start + 4096, len(raw)))))
                library_hash = release.file_hash(Path(reader.lib._name))
            if digest.hexdigest() != source_hash:
                raise ValueError(f"Source bytes changed in {layout}-{codec}")
            artifacts[path.stem] = {**meta, "sha256": release.file_hash(path),
                                    "reconstructed_sha256": digest.hexdigest()}
            print(path.stem, "bytes", path.stat().st_size, "compressed blocks", meta["compressed_blocks"],
                  flush=True)
    return artifacts, source_hash, library_hash, len(training_ids)


def bench(raw, paths, documents, batch):
    requests = [np.concatenate(documents[i:i + batch]) for i in range(0, len(documents), batch)]
    expected = [raw[ids].tobytes() for ids in requests]
    outputs = [np.empty((len(ids), raw.shape[1] * 4), dtype=np.uint8) for ids in requests]
    rounds = 4 if batch == 1 else 8
    with ExitStack() as stack:
        readers = {}
        for name, path in paths.items():
            for budget in ((0,) if name.endswith("-raw") else (0, CACHE_BYTES)):
                label = name if not budget else name + "-cache"
                readers[label] = stack.enter_context(NativeRows(path, cache_bytes=budget))
        names = tuple(readers)
        counters = ("last_block_reads", "last_decompressions", "last_compressed_bytes", "last_decoded_bytes")
        rows = {name: {"samples_us": [], "work": []} for name in names}
        for ids, output, reference in zip(requests, outputs, expected):
            for reader in readers.values():
                if reader.gather_array(ids, out=output).tobytes() != reference:
                    raise ValueError("Warm-up row-byte mismatch")
        for repeat in range(rounds):
            for index, (ids, output, reference) in enumerate(zip(requests, outputs, expected)):
                offset = (index + repeat) % len(names)
                order = names[offset:] + names[:offset]
                if (repeat + index // len(names)) % 2:
                    order = order[::-1]
                for name in order:
                    reader = readers[name]
                    start = time.perf_counter_ns()
                    reader.gather_array(ids, out=output)
                    elapsed_us = (time.perf_counter_ns() - start) / 1000
                    if output.tobytes() != reference:
                        raise ValueError(f"Timed row-byte mismatch for {name}")
                    rows[name]["samples_us"].append(elapsed_us)
                    rows[name]["work"].append([getattr(reader, counter) for counter in counters])
    for row in rows.values():
        row.update(p50_us=float(np.median(row["samples_us"])), p95_us=float(np.quantile(row["samples_us"], .95)),
                   mean_work=np.mean(row["work"], axis=0).tolist())
    return {"rounds": rounds, "rows_per_request": [len(ids) for ids in requests], "counters": counters,
            "arms": rows, "all_row_bytes_identical": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-script", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cores", type=int, nargs=2, required=True)
    args = parser.parse_args()
    if __version__ != "0.6.0":
        parser.error("Install the NGramStore v0.6.0 release wheel")
    if len(set(args.cores)) != 2 or not set(args.cores) <= os.sched_getaffinity(0):
        parser.error("Select two distinct allowed host cores")
    os.environ.pop("MEFT_ROWS_LIBRARY", None)
    os.sched_setaffinity(0, {args.cores[0]})
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    release = load_release_script(args.release_script)
    torch.manual_seed(release.SEED)
    torch.use_deterministic_algorithms(True)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    training, labels, train_hash = release.subset(args.input_dir / "train.csv", release.TRAIN_PER_CLASS)
    heldout, _, test_hash = release.subset(args.input_dir / "test.csv", release.TEST_PER_CLASS)
    source = root / "rows.f32"
    vocab, _ = release.train(training, labels, source)
    documents = [np.fromiter((vocab[key] for key in release.keys(doc) if key in vocab), np.int64)
                 for doc in heldout[::4]]
    raw = np.memmap(source, mode="r", dtype="<f4", shape=(len(vocab), release.DIM))
    artifacts, source_hash, library_hash, train_ids = build_layouts(release, root, source, raw, training, vocab)
    paths = {name: root / (name + ".men") for name in artifacts}
    for index, core in enumerate(args.cores, start=1):
        os.sched_setaffinity(0, {core})
        timings = {}
        for batch in (1, 32):
            timings[str(batch)] = bench(raw, paths, documents, batch)
            print(f"run {index} batch {batch}:",
                  {key: round(row["p50_us"], 2) for key, row in timings[str(batch)]["arms"].items()}, flush=True)
        report = {"status": "passed", "package": __version__, "script_sha256": release.file_hash(Path(__file__)),
                  "release_script_sha256": release.file_hash(args.release_script),
                  "base_table_sha256": source_hash, "library_sha256": library_hash,
                  "input": {"training_indices_sha256": train_hash, "heldout_indices_sha256": test_hash,
                            "training_ids": train_ids, "heldout_documents": len(documents),
                            "heldout_ids_sha256": sha256(np.concatenate(documents).astype("<i8").tobytes()).hexdigest()},
                  "protocol": {"core": core, "block_rows": BLOCK_ROWS, "cache_bytes": CACHE_BYTES,
                               "random_seed": RANDOM_SEED, "timing_scope": "prepared IDs to host row bytes"},
                  "environment": {"platform": platform.platform(), "python": platform.python_version(),
                                  "numpy": np.__version__, "torch": torch.__version__},
                  "artifacts": artifacts, "timings": timings}
        with gzip.open(root / f"run-{index}.json.gz", "wt", encoding="utf-8") as file:
            json.dump(report, file, allow_nan=False)


if __name__ == "__main__":
    main()
