# Pool on the host before GPU classification

On two NVIDIA A800 runs with the same AG News classifier, NGramStore host
pooling sent **95.1× fewer host-to-device tensor bytes** than gathering rows
and pooling on CUDA. Compared with raw mmap plus CUDA pooling, text-to-logits
p50 fell **29.9–30.7% at batch 1** and **7.9–10.4% at batch 32**. All four arms
produced byte-identical checked FP32 means and logits.

## Results

Values below are milliseconds per completed request. Run 2 used a second A800
on the same host. Both used the same host core, wheel, table hashes, held-out
documents, and paired schedule.

| Documents per call | Table and pooling | Run 1 p50 / p95 | Run 2 p50 / p95 |
| ---: | --- | ---: | ---: |
| 1 | Raw mmap, CUDA pool | 1.254 / 2.143 | 1.269 / 2.163 |
| 1 | NGramStore, CUDA pool | 1.281 / 2.183 | 1.295 / 2.181 |
| 1 | Raw mmap, NumPy host pool | 0.888 / 1.670 | 0.892 / 1.686 |
| 1 | **NGramStore, native host pool** | **0.879 / 1.682** | **0.879 / 1.678** |
| 32 | Raw mmap, CUDA pool | 4.219 / 5.667 | 3.941 / 5.122 |
| 32 | NGramStore, CUDA pool | 4.286 / 5.275 | 3.967 / 4.975 |
| 32 | Raw mmap, NumPy host pool | 5.004 / 6.061 | 4.800 / 5.910 |
| 32 | **NGramStore, native host pool** | **3.780 / 4.827** | **3.630 / 4.557** |

At batch 1, raw mmap with NumPy host pooling and native host pooling had similar
median latency. At batch 32, the NumPy host path was slower than raw mmap with
CUDA pooling, while native host pooling cut p50 by **24.4–24.5%** versus the
NumPy host path. The native host path beat raw mmap plus CUDA pooling on the
p50 of all nine rounds in each batch size and run.

| Documents per call | CUDA pooling / mean H2D bytes | Host pooling / mean H2D bytes |
| ---: | ---: | ---: |
| 1 | 48,700 | 512 |
| 32 | 1,558,400 | 16,384 |

These counts cover input tensor payloads. The CUDA pooling path sends FP32
rows and int64 bag lengths. The host pooling path sends the FP32 output of
each bag. Device output traffic and driver scheduling are outside this byte
count. The underlying native table is **74.6 MiB** versus **414.0 MiB** for the
raw table.

## Workload and correctness

- Frozen AG News classifier from the v0.6.0 benchmark. It uses 847,821 rows
  with 128 FP32 values per row. Training uses a fixed 16,384-document sample.
  Timing uses 512 held-out documents, two warm-up passes, and nine timed rounds.
  The four backend orders rotate within each round.
- Timing starts with raw text and ends with FP32 logits in host memory. It
  includes tokenization, ID resolution, host reads, transfers, pooling, and
  the GPU head. Each arm accumulates and divides in FP64, rounds the mean to
  FP32, and evaluates the same FP64 GPU head. This rounding point is specific
  to this comparison.
- Every arm matched the raw mmap/CUDA reference logits byte for byte on all
  timed calls. Warm-up checks also compared the pooled vectors byte for byte.
  A separate CPU check exercised leading, internal, and trailing empty bags
  and all-empty input.
- AMD EPYC 7713, NVIDIA A800 80GB, Python 3.11.15, NumPy 2.2.6, PyTorch
  2.11.0 with CUDA 13.0. One host worker, warm file pages, zero native cache.
  The results describe this classifier and request shape. Models that need
  individual rows on-device have a different transfer contract.

[Frozen protocol](protocol.md) · [Run 1 raw data](timings.json.gz) ·
[Run 2 raw data](timings-replication.json.gz) ·
[Host-to-GPU integration example](../../docs/guides/native_ngram_memory.md#pool-on-the-host-before-gpu-inference)

## Reproduce

From the repository root on Linux x86-64 with Python 3.11 and a CUDA 13.0
compatible NVIDIA driver, use the published v0.6.0 wheel and pinned training
script. Select one available device for `CUDA_VISIBLE_DEVICES`.

```bash
repo=$PWD
workdir=$(mktemp -d)
cd "$workdir"
base=https://github.com/initial-d/ngram-store/releases/download/v0.6.0
wheel=ngram_store-0.6.0-py3-none-linux_x86_64.whl
curl -fsSLO "$base/$wheel"
curl -fsSLO "$base/benchmark_ngramstore_gpu.py"
printf '%s  %s\n' 877e1ce99f530fa3309db63ec79fd45c0481fb26786269a82f3985fefd11df9d "$wheel" |
  sha256sum -c -
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install --no-deps "./$wheel"
python -m pip install numpy==2.2.6
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130

CUDA_VISIBLE_DEVICES=0 python "$repo/examples/benchmark_gpu_host_pooling.py" \
  --release-script benchmark_ngramstore_gpu.py --input-dir ag-news --output-dir run
python -S "$repo/evidence/gpu_host_pooling_20261211/verify.py" run/timings.json.gz
```

The example validates the release script and dataset SHA-256 hashes before
training. To check the archived measurements without downloading data or
installing Torch, run `python -S evidence/gpu_host_pooling_20261211/verify.py`.
