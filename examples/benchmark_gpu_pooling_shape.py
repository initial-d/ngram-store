"""Measure pooling placement across a fixed batch-size and row-count grid."""

import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import time

from benchmark_gpu_host_pooling import cuda_mean, load_release_script, mmap_host_mean, np, torch
from ngram_store import NativeRows, __version__, pack_native


BATCHES = (1, 8, 32, 128)
ROWS_PER_BAG = (1, 8, 32, 128, 256)
ARMS = ("mmap_cuda", "mmap_host", "native_cuda", "native_staged", "native_fused")
SEED, REQUESTS, WARMUPS, ROUNDS = 32321, 10, 2, 5
RTOL, ATOL = 1e-6, 2e-6
CHUNK_ROWS = 4096


def compare(actual, expected):
    if actual.tobytes() == expected.tobytes():
        return True
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=False)
    return False


def measure(trace, batch, n_rows, head, raw, native_path):
    rng = np.random.default_rng([SEED, batch, n_rows])
    width = batch * n_rows
    starts = rng.integers(0, len(trace), size=REQUESTS)
    requests = [np.take(trace, np.arange(start, start + width), mode="wrap") for start in starts]
    offsets = np.arange(batch + 1, dtype=np.int64) * n_rows
    lengths = np.diff(offsets)
    with NativeRows(native_path) as staged, NativeRows(native_path, raw_bag_fusion=True) as fused:
        readers = {"native_staged": staged, "native_fused": fused}

        def predict(ids, arm, inspect=False):
            if arm in readers:
                pooled = readers[arm].embedding_bag_array(ids, offsets, mode="mean", chunk_rows=CHUNK_ROWS)
                features = torch.from_numpy(pooled).to("cuda")
                payload = pooled.nbytes
            elif arm == "mmap_host":
                pooled = mmap_host_mean(raw, ids, offsets)
                features = torch.from_numpy(pooled).to("cuda")
                payload = pooled.nbytes
            else:
                rows = raw[ids] if arm == "mmap_cuda" else staged.gather_array(ids).view("<f4")
                features = cuda_mean(rows, lengths)
                payload = rows.nbytes + lengths.nbytes
            logits = head(features.to(torch.float64)).float().cpu().numpy()
            return logits, payload, features.cpu().numpy() if inspect else None

        expected = [predict(ids, "mmap_cuda", inspect=True) for ids in requests]
        stats = {arm: {"samples_ms": [], "means_byte_identical": True, "logits_byte_identical": True}
                 for arm in ARMS}

        def check(result, reference, arm):
            logits, payload, means = result
            ref_logits, ref_payload, ref_means = reference
            stats[arm]["logits_byte_identical"] &= compare(logits, ref_logits)
            np.testing.assert_array_equal(logits.argmax(axis=1), ref_logits.argmax(axis=1))
            if means is not None:
                stats[arm]["means_byte_identical"] &= compare(means, ref_means)
            assert payload == (ref_payload if arm.endswith("_cuda") else batch * raw.shape[1] * 4)
            stats[arm]["host_to_device_bytes"] = payload

        for _ in range(WARMUPS):
            for ids, reference in zip(requests, expected):
                for arm in ARMS:
                    check(predict(ids, arm, inspect=True), reference, arm)
        for round_index in range(ROUNDS):
            for index, (ids, reference) in enumerate(zip(requests, expected)):
                shift = (round_index + index) % len(ARMS)
                order = ARMS[shift:] + ARMS[:shift]
                if (index // len(ARMS) + round_index) % 2:
                    order = order[::-1]
                for arm in order:
                    torch.cuda.synchronize()
                    start = time.perf_counter_ns()
                    result = predict(ids, arm)
                    elapsed = (time.perf_counter_ns() - start) / 1e6
                    check(result, reference, arm)
                    stats[arm]["samples_ms"].append(elapsed)
        for arm, reader in readers.items():
            stats[arm]["row_staging_bytes"] = reader.last_bag_staging_bytes
        for arm in ARMS:
            samples = stats[arm]["samples_ms"]
            stats[arm]["p50_ms"] = float(np.median(samples))
            stats[arm]["p95_ms"] = float(np.quantile(samples, .95))
    return {"batch": batch, "rows_per_bag": n_rows, "starts": starts.tolist(), "arms": stats}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-script", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    selector = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not selector or "," in selector or torch.cuda.device_count() != 1:
        parser.error("Select one NVIDIA device with CUDA_VISIBLE_DEVICES")
    if __version__ != "0.6.0":
        parser.error("Install the NGramStore v0.6.0 release wheel")
    os.environ.pop("MEFT_ROWS_LIBRARY", None)
    release = load_release_script(args.release_script)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(release.SEED)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    train, labels, train_hash = release.subset(args.input_dir / "train.csv", release.TRAIN_PER_CLASS)
    test, _, test_hash = release.subset(args.input_dir / "test.csv", release.TEST_PER_CLASS)
    raw_path, native_path = args.output_dir / "rows.f32", args.output_dir / "rows.men"
    vocab, head = release.train(train, labels, raw_path)
    trace = np.fromiter((vocab[key] for doc in test for key in release.keys(doc) if key in vocab), np.int64)
    pack_native(raw_path, native_path, release.DIM * 4, block_rows=16, deduplicate=True, compress=False)
    raw = np.memmap(raw_path, mode="r", dtype="<f4", shape=(len(vocab), release.DIM))
    before = release.gpu_snapshot(selector)
    free, total = torch.cuda.mem_get_info()
    if free < 4 * (1 << 30):
        raise RuntimeError("Select a device with at least 4 GiB free")
    torch.cuda.set_per_process_memory_fraction((512 * (1 << 20)) / total)
    head.to(device="cuda", dtype=torch.float64)
    shapes = [(batch, rows) for batch in BATCHES for rows in ROWS_PER_BAG]
    np.random.default_rng(SEED).shuffle(shapes)
    results = []
    with torch.inference_mode(), NativeRows(native_path) as probe:
        library_sha = release.file_hash(Path(probe.lib._name))
        for batch, n_rows in shapes:
            cell = measure(trace, batch, n_rows, head, raw, native_path)
            cell["gpu_after"] = release.gpu_snapshot(selector)
            results.append(cell)
            medians = ", ".join(f"{k}={v['p50_ms']:.3f}" for k, v in cell["arms"].items())
            print(f"batch={batch:3d} rows/bag={n_rows:3d} p50 ms {medians}", flush=True)
    report = {
        "status": "passed", "release": __version__, "script_sha256": release.file_hash(Path(__file__)),
        "release_script_sha256": release.file_hash(args.release_script), "library_sha256": library_sha,
        "protocol": {"seed": SEED, "warmups": WARMUPS, "rounds": ROUNDS, "requests_per_round": REQUESTS,
                     "chunk_rows": CHUNK_ROWS, "atol": ATOL, "rtol": RTOL},
        "input": {"rows": len(vocab), "dim": release.DIM, "trace_ids": len(trace),
                  "trace_sha256": sha256(trace.astype("<i8", copy=False).tobytes()).hexdigest(),
                  "train_indices_sha256": train_hash, "test_indices_sha256": test_hash,
                  "raw_sha256": release.file_hash(raw_path), "native_sha256": release.file_hash(native_path)},
        "environment": {"gpu_before": before, "gpu_after": release.gpu_snapshot(selector),
                        "torch": torch.__version__, "cuda": torch.version.cuda, "numpy": np.__version__,
                        "python": platform.python_version(), "os": platform.platform()},
        "cells": results,
    }
    with gzip.open(args.output_dir / "shape-grid.json.gz", "wt", encoding="utf-8") as file:
        json.dump(report, file, allow_nan=False)


if __name__ == "__main__":
    main()
