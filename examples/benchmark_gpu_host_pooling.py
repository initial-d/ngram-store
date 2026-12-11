"""Compare host and CUDA pooling with the NGramStore v0.6.0 AG News workload."""

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import platform
import time

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(variable, "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from ngram_store import NativeRows, __version__, pack_native


RELEASE_SCRIPT_SHA256 = "2286de7266f56177d329dacc94ddfd69ca965bdefddaf41831a9512bac586288"
ARMS = ("mmap_cuda_pool", "native_cuda_pool", "mmap_host_pool", "native_host_pool")
ORDERS = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
REFERENCE = ARMS[0]
RTOL, ATOL = 1e-6, 2e-6
WARMUPS, ROUNDS = 2, 9


def load_release_script(path):
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != RELEASE_SCRIPT_SHA256:
        raise ValueError("Release benchmark script checksum mismatch")
    specification = importlib.util.spec_from_file_location("ngram_release_benchmark", path)
    release = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(release)
    return release


def mmap_host_mean(mapped, ids, offsets):
    """Pool a ragged FP32 mmap gather in FP64, including empty documents."""
    counts = np.diff(offsets)
    nonempty = counts != 0
    features = np.zeros((len(counts), mapped.shape[1]), dtype=np.float32)
    if len(ids):
        summed = np.add.reduceat(mapped[ids], offsets[:-1][nonempty], axis=0, dtype=np.float64)
        features[nonempty] = summed / counts[nonempty, None]
    return features


def cuda_mean(rows, counts):
    """Upload FP32 rows and int64 lengths, then pool and round on CUDA."""
    values = torch.from_numpy(rows).to("cuda").to(torch.float64)
    lengths = torch.from_numpy(counts).to("cuda")
    if len(rows):
        summed = torch.segment_reduce(values, "sum", lengths=lengths, unsafe=True)
    else:
        summed = torch.zeros((len(counts), rows.shape[1]), dtype=torch.float64, device="cuda")
    return (summed / lengths.clamp_min(1).unsqueeze(1)).float()


def check(actual, expected, stats, label):
    stats[label + "_byte_identical"] &= actual.tobytes() == expected.tobytes()
    stats[label + "_max_abs"] = max(stats[label + "_max_abs"],
                                     float(np.max(np.abs(actual - expected), initial=0)))
    np.testing.assert_allclose(actual, expected, rtol=RTOL, atol=ATOL, equal_nan=False)


def run_batch(release, docs, labels, vocabulary, head, mapped, native, batch_size, selector):
    def predict(batch, arm, inspect=False):
        ids, offsets = release.flatten([
            np.fromiter((vocabulary[key] for key in release.keys(doc) if key in vocabulary), np.int64)
            for doc in batch
        ])
        if arm == "native_host_pool":
            pooled = native.embedding_bag_array(ids, offsets, mode="mean")
            features = torch.from_numpy(pooled).to("cuda")
            transfer = pooled.nbytes
        elif arm == "mmap_host_pool":
            pooled = mmap_host_mean(mapped, ids, offsets)
            features = torch.from_numpy(pooled).to("cuda")
            transfer = pooled.nbytes
        else:
            counts = np.diff(offsets)
            rows = native.gather_array(ids).view("<f4") if arm == "native_cuda_pool" else mapped[ids]
            features = cuda_mean(rows, counts)
            transfer = rows.nbytes + counts.nbytes
        logits = head(features.to(torch.float64)).float().cpu().numpy()
        return logits, transfer, features.cpu().numpy() if inspect else None

    batches = [docs[start:start + batch_size] for start in range(0, len(docs), batch_size)]
    expected = [predict(batch, REFERENCE, inspect=True) for batch in batches]
    accuracy = float(np.mean(np.concatenate([e[0] for e in expected]).argmax(axis=1) == labels))
    if accuracy <= 0.25:
        raise ValueError("The fixed AG News subset did not exceed chance accuracy")
    summary = {arm: {"logits_byte_identical": True, "features_byte_identical": True,
                     "logits_max_abs": 0., "features_max_abs": 0.,
                     "samples_ms": [], "transfer_bytes": []} for arm in ARMS}

    def validate(result, reference, arm):
        logits, transfer, features = result
        reference_logits, reference_transfer, reference_features = reference
        stats = summary[arm]
        check(logits, reference_logits, stats, "logits")
        np.testing.assert_array_equal(logits.argmax(axis=1), reference_logits.argmax(axis=1))
        if features is not None:
            check(features, reference_features, stats, "features")
        expected_bytes = batch_size * mapped.shape[1] * 4 if arm.endswith("_host_pool") else reference_transfer
        if transfer != expected_bytes:
            raise ValueError(f"Unexpected transfer size for {arm}")

    for _ in range(WARMUPS):
        for index, batch in enumerate(batches):
            for arm in ARMS:
                validate(predict(batch, arm, inspect=True), expected[index], arm)

    snapshots = []
    for round_index in range(ROUNDS):
        snapshots.append(release.gpu_snapshot(selector))
        for index, batch in enumerate(batches):
            for arm_index in ORDERS[(round_index + index) % len(ORDERS)]:
                arm = ARMS[arm_index]
                torch.cuda.synchronize()
                start = time.perf_counter_ns()
                result = predict(batch, arm)
                elapsed_ms = (time.perf_counter_ns() - start) / 1e6
                validate(result, expected[index], arm)
                summary[arm]["samples_ms"].append(elapsed_ms)
                summary[arm]["transfer_bytes"].append(result[1])

    for arm, stats in summary.items():
        samples = stats["samples_ms"]
        stats.update(p50_ms=float(np.median(samples)), p95_ms=float(np.quantile(samples, .95)),
                     documents_per_second=len(samples) * batch_size * 1000 / sum(samples),
                     total_host_to_device_bytes=sum(stats["transfer_bytes"]))
        print(f"batch {batch_size:2d} {arm}: p50 {stats['p50_ms']:.3f} ms", flush=True)
    return {"accuracy": accuracy, "snapshots": snapshots,
            "reference_logits_sha256": hashlib.sha256(np.concatenate([e[0] for e in expected]).tobytes()).hexdigest(),
            "arms": summary}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-script", type=Path, required=True)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    selector = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not selector or "," in selector or torch.cuda.device_count() != 1:
        parser.error("Set CUDA_VISIBLE_DEVICES to one NVIDIA device")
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

    train_docs, train_labels, train_hash = release.subset(args.input_dir / "train.csv", release.TRAIN_PER_CLASS)
    test_docs, test_labels, test_hash = release.subset(args.input_dir / "test.csv", release.TEST_PER_CLASS)
    raw_path, native_path = args.output_dir / "rows.f32", args.output_dir / "rows.men"
    vocabulary, head = release.train(train_docs, train_labels, raw_path)
    storage = pack_native(raw_path, native_path, release.DIM * 4, block_rows=16,
                          deduplicate=True, compress=False)
    before = release.gpu_snapshot(selector)
    free, total = torch.cuda.mem_get_info()
    if free < 4 * (1 << 30):
        raise RuntimeError("Select a device with at least 4 GiB free")
    torch.cuda.set_per_process_memory_fraction((512 * (1 << 20)) / total)
    head.to(device="cuda", dtype=torch.float64)
    mapped = np.memmap(raw_path, mode="r", dtype="<f4", shape=(len(vocabulary), release.DIM))
    with NativeRows(native_path, cache_bytes=0) as native, torch.inference_mode():
        library = release.file_hash(Path(native.lib._name))
        batches = {str(size): run_batch(release, test_docs, test_labels, vocabulary, head,
                                      mapped, native, size, selector) for size in (1, 32)}
    report = {
        "status": "passed", "release": __version__, "library_sha256": library,
        "script_sha256": release.file_hash(Path(__file__)), "release_script_sha256": RELEASE_SCRIPT_SHA256,
        "data": {"csv_sha256": release.DATA_HASHES, "seed": release.SEED,
                 "train_documents": len(train_docs), "test_documents": len(test_docs),
                 "train_indices_sha256": train_hash, "test_indices_sha256": test_hash},
        "model": {"rows": len(vocabulary), "dim": release.DIM, "unique_native_rows": storage["unique_rows"],
                  "raw_bytes": raw_path.stat().st_size, "raw_sha256": release.file_hash(raw_path),
                  "native_bytes": native_path.stat().st_size, "native_sha256": release.file_hash(native_path)},
        "environment": {"os": platform.platform(), "python": platform.python_version(), "numpy": np.__version__,
                        "torch": torch.__version__, "cuda": torch.version.cuda,
                        "gpu_before": before, "gpu_after": release.gpu_snapshot(selector),
                        "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()},
        "protocol": {"warmup_passes": WARMUPS, "rounds": ROUNDS, "orders": ORDERS,
                     "rtol": RTOL, "atol": ATOL, "reference_arm": REFERENCE},
        "batches": batches,
    }
    with gzip.open(args.output_dir / "timings.json.gz", "wt", encoding="utf-8") as file:
        json.dump(report, file, allow_nan=False)


if __name__ == "__main__":
    main()
