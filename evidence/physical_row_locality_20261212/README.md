# Same rows, different physical placement

Randomly permuting the physical rows made the zlib artifact just **0.26%**
larger than first-occurrence order, while CPU gather p50 rose **42.8–42.9%**
at batch 1 and **44.1–44.7%** at batch 32 with the decoded-block cache
disabled. With raw blocks the same permutation raised p50 **2.5–2.6%**
and **5.2–5.9%**, respectively. Both trials read identical row bytes.

## Results

The compressed table sizes are 68.720 MiB for first occurrence, 68.900 MiB
for random order, and 68.384 MiB for training-frequency order. All three raw
variants are exactly 78,009,888 bytes (74.396 MiB). Each variant keeps 138,980
physical rows and the same original-ID cardinality. Within each table the
logical rows are byte-identical to the source FP32 table.

| Batch | Layout, zlib without decoded cache | Mean blocks per call | Mean decoded MiB per call | p50, core 1 / core 2 (ms) |
| ---: | --- | ---: | ---: | ---: |
| 1 | First occurrence | 51.1 | 1.598 | 11.584 / 11.576 |
| 1 | Random | 74.0 | 2.313 | 16.544 / 16.543 |
| 1 | Training frequency | 52.1 | 1.627 | 11.738 / 11.753 |
| 32 | First occurrence | 833.5 | 26.047 | 189.917 / 189.203 |
| 32 | Random | 1,211.2 | 37.841 | 273.730 / 273.689 |
| 32 | Training frequency | 781.8 | 24.430 | 177.831 / 177.609 |

At 64 × 128 FP32 values, a full block expands to 32 KiB. The random
permutation caused roughly **45%** more block decodes at both batch sizes.
The raw control counted the same number of logical blocks and recorded zero
decoder bytes. At batch 1 its p50 was about 38–39 µs across all three orders.
Native blocks count work at the reader. File-page faults and storage-device
reads are outside this measurement.

Training-frequency ordering gives mixed results. With the decoded cache
disabled it slightly increases batch-1 p50 and reduces batch-32 p50
**6.1–6.4%** versus first occurrence. With a 4 MiB decoded-block cache it
reduces p50 **3.8–3.9%** at batch 1 and **4.5–5.2%** at batch 32. The random
layout still loses at both batch sizes with that cache. Frequency order
aggregates training occurrences across all aliases of each physical row.
First occurrence comes from the original row registry, which was assigned by
walking training documents. This comparison captures the value of preserving
or changing locality in that specific registry and held-out query stream.

## Scope and verification

The frozen AG News table has 847,821 original rows of 128 FP32 values. We
rebuilt it using the v0.6.0 release reproduction script. Layouts use only
training statistics and explicit native forwarding. All six complete tables
reconstructed to the same source SHA-256. All timed queries and warm-up reads
were compared against the original row bytes. The two replays use the same
128 documents selected every fourth from the fixed 512 held-out documents.
The timing archives contain 512 samples per arm at batch 1 and 32 at batch 32,
along with p95 and per-call counters.

One AMD EPYC 7713 host, two physical cores used sequentially, warm file pages,
Python 3.11.15, NumPy 2.2.6, and the installed v0.6.0 native wheel. Timing starts
at prepared original row IDs and ends at the host output buffer. Pooling,
tokenization, device transfer and cold I/O have separate timing boundaries.

[Protocol](protocol.md) · [Run 1 raw measurements](run-1.json.gz) ·
[Run 2 raw measurements](run-2.json.gz)

## Reproduce

From this checkout on Linux x86-64 with Python 3.11, use the released wheel and
the pinned training runner. Replace `80 81` with two allowed physical CPU cores.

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
CUDA_VISIBLE_DEVICES="" python "$repo/examples/benchmark_physical_row_locality.py" \
  --release-script benchmark_ngramstore_gpu.py --input-dir ag-news --output-dir replay --cores 80 81
```

From the checkout, run the standard-library verifier.

```bash
python -S evidence/physical_row_locality_20261212/verify.py
```

Pass the two generated report paths to verify a fresh replay. The benchmark
verifies the release script and dataset hashes before creating the table.
