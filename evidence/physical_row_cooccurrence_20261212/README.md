# Request-level row placement and a training co-occurrence layout

## Archived request pairs

The original AG News replays used the same 128 hold-out documents on two
physical EPYC 7713 cores, sequentially. For each core and document, pair the
first-occurrence and random zlib calls from the same repeat, with the decoded
cache disabled. Reduce repeats to the median paired latency difference. Use
the native decompression counter, which is invariant across repeats for that
request and arm. Rank the tail by the random arm's per-document median
latency on each core.

| CPU | Random slower and more decodes | Pearson r | Fit slope (µs per extra decode) | Slowest 7 random documents with more decodes | Tail median extra decodes / latency |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 80 | 128/128 | 0.99976 | 228.96 | 7/7 | 46 / 10.501 ms |
| 81 | 128/128 | 0.99961 | 227.93 | 7/7 | 46 / 10.495 ms |

Ordinary least squares with an intercept accounts for 99.92–99.95% of
observed across-request variation in the paired latency difference here.
The slope describes this replay. Each core saw the same documents. Batch 32
has four distinct requests with eight repeats each. All four decoded more
and ran slower under random order, on both cores. The batch-32 upper quantile
describes this replay of four requests.

| Batch | Layout, zlib without decoded cache | CPU 80 p50 / p95 (ms) | CPU 81 p50 / p95 (ms) |
| ---: | --- | ---: | ---: |
| 1 | First occurrence | 11.584 / 16.887 | 11.576 / 16.905 |
| 1 | Random | 16.544 / 26.714 | 16.543 / 26.648 |
| 1 | Training frequency | 11.738 / 17.881 | 11.753 / 17.910 |
| 32 | First occurrence | 189.917 / 199.119 | 189.203 / 199.748 |
| 32 | Random | 273.730 / 286.314 | 273.689 / 286.423 |
| 32 | Training frequency | 177.831 / 190.818 | 177.609 / 191.047 |

## Co-occurrence replay protocol

Reuse the exact frozen FP32 file and six baseline files from the
[original replay](../physical_row_locality_20261212/README.md). The runner
checks the base table hash, input trace, and archived artifacts before use.
Map each training document to its set of unique physical rows. Independently
permute the training document IDs four times with NumPy's default generator
and seed 38957. A row's signature in each permutation is the minimum
document rank among documents containing it. Sort physical rows
lexicographically by the four signature values, with the original physical
row as tie-breaker. This groups rows with similar training-document sets
without building an all-pairs co-occurrence matrix. Layout construction uses
the training documents only.

Pack the resulting order as raw and zlib files with 64 rows per block, and
verify that both reconstruct the original row bytes by hash. Replay the
baseline and new layouts together on cores 80 and 81 at batch 1 and 32,
with zero and 4 MiB decoded cache for each zlib file. Use the existing
benchmark's interleaving, warm-ups, and byte checks.

## Co-occurrence results

All four orders ran together in both new replays. The co-occurrence zlib
file is 72,003,156 bytes (68.668 MiB), 0.077% smaller than first occurrence.
Its raw file matches the controls' size. Both new files reconstruct the same
FP32 SHA-256, and every timed read returned the reference bytes.

| Batch | Decoded cache | Layout | Mean decodes | CPU 80 p50 / p95 (ms) | CPU 81 p50 / p95 (ms) |
| ---: | ---: | --- | ---: | ---: | ---: |
| 1 | 0 | First occurrence | 51.12 | 11.641 / 16.985 | 11.575 / 16.879 |
| 1 | 0 | Random | 74.03 | 16.591 / 27.073 | 16.546 / 26.822 |
| 1 | 0 | Training frequency | 52.08 | 11.812 / 17.972 | 11.744 / 18.043 |
| 1 | 0 | Training co-occurrence | 49.89 | 11.364 / 17.031 | 11.304 / 16.828 |
| 1 | 4 MiB | First occurrence | 38.53 | 8.936 / 13.589 | 8.872 / 13.461 |
| 1 | 4 MiB | Random | 61.65 | 13.832 / 23.087 | 13.749 / 22.863 |
| 1 | 4 MiB | Training frequency | 37.31 | 8.585 / 14.004 | 8.522 / 13.884 |
| 1 | 4 MiB | Training co-occurrence | 37.73 | 8.771 / 13.149 | 8.703 / 13.012 |
| 32 | 0 | First occurrence | 833.50 | 191.814 / 198.668 | 189.559 / 199.566 |
| 32 | 0 | Random | 1211.25 | 274.069 / 285.938 | 273.249 / 286.813 |
| 32 | 0 | Training frequency | 781.75 | 180.330 / 191.248 | 179.315 / 190.521 |
| 32 | 0 | Training co-occurrence | 836.75 | 190.413 / 196.996 | 189.658 / 196.454 |
| 32 | 4 MiB | First occurrence | 800.75 | 183.482 / 193.096 | 182.853 / 192.612 |
| 32 | 4 MiB | Random | 1142.50 | 261.727 / 270.138 | 261.995 / 270.098 |
| 32 | 4 MiB | Training frequency | 760.50 | 173.750 / 187.003 | 176.129 / 186.927 |
| 32 | 4 MiB | Training co-occurrence | 804.50 | 183.126 / 191.198 | 183.228 / 190.630 |

At batch 1 with cache disabled, MinHash reduces mean decodes from 51.12 to
49.89 and p50 by 2.3–2.4% versus first occurrence. The p95 difference is
within ±0.06 ms. At batch 32 it decodes slightly more blocks than first
occurrence and is 5.6–5.8% slower at p50 than the frequency layout.
With 4 MiB cache, MinHash also trails the frequency layout at p50 for
both batch sizes. Its batch-1 p95 is lower than both baselines on both cores.

[Run 1 raw timings](run-1.json.gz) · [Run 2 raw timings](run-2.json.gz) ·
[Per-request pairs and quantile checks](request-analysis.json)

## Reproduce

Run the [co-occurrence benchmark](../../examples/benchmark_physical_row_cooccurrence.py)
and [analysis script](analyze.py) from the repository root. Follow the original
replay's setup and use its output directory as
`baseline-replay`. Use the same pinned release script and input directory.

```sh
CUDA_VISIBLE_DEVICES="" python examples/benchmark_physical_row_cooccurrence.py \
  --release-script benchmark_ngramstore_gpu.py --input-dir ag-news \
  --baseline-dir baseline-replay --output-dir cooccurrence-replay --cores 80 81

python -S evidence/physical_row_cooccurrence_20261212/analyze.py \
  evidence/physical_row_locality_20261212/run-{1,2}.json.gz \
  evidence/physical_row_cooccurrence_20261212/run-{1,2}.json.gz
```
