# When does zero-staging host pooling pay off?

On two NVIDIA A800 devices, default native host pooling had lower prepared-ID
to-logits p50 than raw mmap with CUDA pooling in each of the 20 measured request
shapes. The margin was **0.1–40.6%** across the 40 paired cells. Direct mmap fusion
removed the native row-staging allocation in every cell. Its p50 could be
lower or higher than staged pooling at the same transfer volume.

## Diagnostic comparisons

| Batch × rows per bag | Comparison | Run 1 p50 (ms) | Run 2 p50 (ms) | H2D input bytes per call |
| --- | --- | ---: | ---: | ---: |
| 1 × 1 | Raw mmap + CUDA | 0.835 | 0.653 | 520 |
| 1 × 1 | Raw mmap + NumPy host | 0.602 | 0.613 | 512 |
| 1 × 1 | NGramStore + staged host | 0.651 | 0.652 | 512 |
| 128 × 128 | NGramStore + CUDA | 2.990 | 3.100 | 8,389,632 |
| 128 × 128 | NGramStore + staged host | 3.028 | 2.898 | 65,536 |
| 128 × 256 | Raw mmap + CUDA | 5.684 | 5.770 | 16,778,240 |
| 128 × 256 | Raw mmap + NumPy host | 21.849 | 21.719 | 65,536 |
| 128 × 256 | NGramStore + staged host | 5.370 | 5.233 | 65,536 |
| 128 × 256 | NGramStore + direct fusion | 6.493 | 6.236 | 65,536 |

For 128 × 256, switching from staged pooling to direct fusion removed
**2 MiB of native row staging**. Median latency increased **19.2–20.9%**
and p95 rose from 6.374 to 7.614 ms and from 5.907 to 7.359 ms. Both host
paths sent 64 KiB of input tensors. The staging counter measures native row
storage and excludes indexes, other scratch allocations, and RSS.

For 128 × 128, native CUDA pooling beat staged host pooling in the first run,
while staged host pooling led in the second. The two runs had the same model
and request spans. This cell shows why a placement rule based on one latency
measurement would be fragile.

The native default is a good starting point for these request shapes, and
fusion is a measured tradeoff when row staging matters. At 8 × 32 the fused
path cut p50 versus staged pooling in both runs (0.775 to 0.704 ms and 0.754
to 0.698 ms). At 1 × 1 the raw mmap host path had the lowest p50 on both cards.
The raw mmap/NumPy host control also shows that reducing input transfer alone
can cost latency. At 128 × 256, NumPy host pooling sent about 1/256 of the
raw CUDA input payload and took about 3.8× as long at p50.

## Measurement and verification

We rebuilt the frozen AG News table from the same inputs as the v0.6.0
host-pooling report and verified its two file hashes. The 48,692 original IDs
come from the same 512 held-out documents. Deterministic spans of that stream
were regrouped into fixed-length bags for the request-shape grid. There are
20 cells and five paths per run, with 50 timed calls per path per cell.
All checked FP32 means and logits were byte-identical across paths.

Timing starts at prepared IDs and ends with host logits. The measured work
includes gathers, pooling, host-to-device transfers, the CUDA classification
head, and return to the CPU. The axes vary request shape, so the results do
not measure document-level model accuracy. The earlier text-to-logits benchmark
also includes tokenization and ID resolution. [Earlier experiment](../gpu_host_pooling_20261211/README.md)

The two runs used different A800 80GB cards on the same AMD EPYC 7713 host,
one host core, warm page cache, no native cache, Python 3.11.15, NumPy 2.2.6,
and PyTorch 2.11.0 with CUDA 13.0. [Protocol](protocol.md) · [Run 1](run-1.json.gz) · [Run 2](run-2.json.gz)

## Reproduce

From this checkout on Linux x86-64, use the v0.6.0 release wheel, Python 3.11,
and an NVIDIA driver supporting CUDA 13.0. Choose two available devices and
run one after the other. The examples rebuild both native and raw tables.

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
python -m pip install "./$wheel" numpy==2.2.6
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu130

for device in 0 1; do
  CUDA_VISIBLE_DEVICES="$device" python "$repo/examples/benchmark_gpu_pooling_shape.py" \
    --release-script benchmark_ngramstore_gpu.py --input-dir ag-news --output-dir "gpu-$device"
done
python -S "$repo/evidence/gpu_pooling_shape_20261212/verify.py" \
  gpu-0/shape-grid.json.gz gpu-1/shape-grid.json.gz
```

Run `python -S evidence/gpu_pooling_shape_20261212/verify.py` from the checkout
to verify the included archives without CUDA or model downloads.
