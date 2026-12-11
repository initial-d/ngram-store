# AG News host versus GPU pooling protocol

Use the frozen AG News classifier, train/test selection, tokenization, and
uncompressed native byte-deduplicated export from the v0.6.0 release benchmark.
Rebuild the frozen table with the pinned release script and compare its hashes
with the release record. Run a two-by-two comparison on the same table and trace:

| Host table | Pooling on host | Pooling on GPU |
| --- | --- | --- |
| Raw FP32 mmap | Batch gather and NumPy FP64 segmented sum | Batch gather and PyTorch CUDA FP64 segmented sum |
| NGramStore FP32 dedup | Native FP64 mean through `embedding_bag_array` | Native batch gather and PyTorch CUDA FP64 segmented sum |

For every arm, round the mean to FP32 before passing it to the same FP64 GPU
head. Return FP32 logits to the CPU. Include tokenization, ID resolution,
lookups, transfers, pooling, head, and CPU return in the timed call. FP32 row
payloads are copied to CUDA before casting to FP64 when pooling on CUDA. Include
the int64 bag lengths in that path's host-to-device payload. Count only the FP32
pooled vectors when pooling on the host. Report tensor payload bytes, excluding
driver overhead and output traffic.

Use the same 512 held-out documents at batches 1 and 32, two full warm-up passes
per arm, and nine timed rounds. Balance the four execution orders within each
round. Synchronize CUDA immediately before each timed call. Record p50/p95
wall latency, per-call durations, host-to-device counts, and GPU utilization
snapshots outside the timing window. Record byte equality and maximum absolute
deviation from raw mmap with CUDA pooling. Use `rtol=1e-6, atol=2e-6` and identical
predictions as the minimum agreement for FP32 means and logits. Check every timed
logit and both tensors in warm-up. Initial inference verifies the reference is
above chance. Throughput and latency use the same completed-call samples.

Run on one NVIDIA A800 with warm file pages, no native cache and one host worker.
Record the CUDA/PyTorch, Python and NumPy versions and deployed C library hash.
The previous v0.6.0 result uses a different rounding point and is kept as a
separate experiment. Compare performance only within this grid. Establishing an
accelerator-independent speedup or a claim about trained LLMs needs other models
and execution traces.
