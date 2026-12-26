# NGramStore

[中文介绍](README.zh-CN.md) · [Try the released wheel](#quick-start) · [Reproducible benchmarks](#deployment-benchmarks) · [Cite](docs/guides/citation_guide.md)

NGramStore is a C and Python storage engine for frozen n-gram embeddings. It
deduplicates identical rows, reads by the model's original IDs, and supports
batched gathers and embedding-bag pooling. Use it with FastText subword tables,
Engram-style token memory, or your own frozen vectors.

[![CI](https://github.com/initial-d/ngram-store/actions/workflows/ci.yml/badge.svg)](https://github.com/initial-d/ngram-store/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/initial-d/ngram-store?label=release)](https://github.com/initial-d/ngram-store/releases/latest)

The project builds on [Memory-Efficient FastText](https://arxiv.org/abs/2506.01254).
Training, ID generation, and the choice of aggregation stay with the model.
[Research questions and experiment archive](evidence/README.md) · [Incidence-grouped training code and results](evidence/incidence_grouped_training_20261226/)

## Research identity

The arXiv paper keeps its original title and is the historical source of the
exact-identity-then-compact idea. NGramStore is the continuing systems artifact
that generalizes that idea from FastText to frozen learned n-gram memory,
embedding bags, and LLM memory tables. Cite the paper for the original method,
and cite the software commit and its evidence report for implementation and
measured systems results.

The current grouped-training source, corrected CUDA memory measurement, logs and
compact result JSON files are archived under
[`evidence/incidence_grouped_training_20261226/`](evidence/incidence_grouped_training_20261226/).


## Components

| Layer | What it does |
| --- | --- |
| Table engine | Lossless block encoding, original-ID forwarding, mmap, decoded-block cache, batched gather. C ABI and Python |
| N-gram structure (optional) | DATrie index over registered string keys, prefix/suffix representative selection, mark-compact export |
| Model adapters | FastText, Engram / TinyEngram / Qwen memory, CPU text classifiers |

`pack` and the structural `layout`/`exact` modes keep source bytes. `joint`
sharing (cosine + norm-ratio guard) and quantization change vectors and are
opt-in.

## Quick start

**Try v0.6.0 without a source checkout.** Use Python 3.10+ and the wheel for
your platform. The three-row check runs without a GPU, model weights, NumPy
or PyTorch. [Release downloads and SHA-256 checksums](https://github.com/initial-d/ngram-store/releases/tag/v0.6.0)

```bash
workdir=$(mktemp -d)
cd "$workdir"
base=https://github.com/initial-d/ngram-store/releases/download/v0.6.0
wheel=ngram_store-0.6.0-py3-none-linux_x86_64.whl
# macOS 26+ ARM64:
# wheel=ngram_store-0.6.0-py3-none-macosx_26_0_arm64.whl
curl -fsSLO "$base/$wheel"
curl -fsSLO "$base/reproduce_quickstart.py"
python3 -m venv .venv
.venv/bin/python -m pip install "./$wheel"
.venv/bin/python reproduce_quickstart.py
```

The check reports `"status": "passed"` and returns
`[[5.0, 6.0], [1.0, 2.0], [5.0, 6.0]]` for original IDs `2 0 2`.
Install the `incidence` extra and pass `--bags` to also verify native pooling.

### From source

From a checkout on Linux or macOS, use Python 3.10+, a C compiler and zlib
headers, then run `python -m pip install .`.

Try a three-row table in a fresh directory. This example uses only the Python
standard library to write the row-major, little-endian float32 input.

```bash
workdir=$(mktemp -d)
cd "$workdir"
python - <<'PY'
from pathlib import Path
from struct import pack

Path("vectors.f32").write_bytes(pack("<6f", 1, 2, 3, 4, 5, 6))
PY

ngram-store pack --input vectors.f32 --dim 2 --output memory.native
ngram-store inspect --store memory.native
ngram-store query --store memory.native --ids 2 0 2
```

The query reports `original_bytes_preserved: true` and returns
`[[5.0, 6.0], [1.0, 2.0], [5.0, 6.0]]` in request order, including the repeated ID.
Python can read the same rows as bytes:

```python
from struct import unpack

from ngram_store import NativeRows

with NativeRows("memory.native/table.men", cache_bytes=4 * 1024**2) as memory:
    assert unpack("<6f", memory.rows([2, 0, 2])) == (5, 6, 1, 2, 5, 6)
```

Run the same checks automatically with [`reproduce_quickstart.py`](examples/reproduce_quickstart.py).
Pass `--bags` after installing the NumPy extra to also verify native pooling.

With NumPy installed, use `ngram-store plan --input vectors.f32 --dim 2 --output planned.native`
to compare the raw and deduplicated uncompressed layouts. Copy the recommended
candidate's `command` to pack the table into the specified directory.

With NumPy installed (`python -m pip install numpy`),
`ngram-store demo-bags --output demo` trains a small model on bundled text and
builds a [certified bag table](docs/guides/try_certified_memory.md).
The [engine guide](docs/guides/evaluator_quickstart.md) walks through a complete
example, and [concepts](docs/concepts.md) explains the terms.

## Deployment benchmarks

| Workload | v0.6.0 measurement |
| --- | --- |
| Deduplicated, uncompressed FP32 CPU gather | 1.57–1.65× the previous gather path on fixed AG News and DBpedia traces. [Report](evidence/native_direct_gather_20261115/README.md) |
| AG News text-to-logits on A800, batch 32 | Native host pooling reduced p50 by 7.9–10.4% versus raw mmap with CUDA pooling, with byte-identical logits. [Report and replay](evidence/gpu_host_pooling_20261211/README.md) |
| Warm-page CPU gathers from zlib tables | Training co-occurrence order reduced batch-1 p50 by 2.3–2.4% versus first-occurrence order. At batch 32, its p50 was 5.6–5.8% higher than frequency order. [Report and raw timings](evidence/physical_row_cooccurrence_20261212/README.md) |

## Results

1. Distinct rows vs hash buckets. On MultiCounterFact with 20,877 edits on frozen
   Qwen 0.6B/4B, independent n-gram rows improve H by 0.41/1.24 pp over hashing
   with matched coverage ([report](evidence/ngram_identity_evidence_20261107/README.md)).
   On smaller grids, held-out perplexity and joint training the gap disappears
   ([details](evidence/README.md#1-does-exact-n-gram-identity-beat-hash-buckets)).
2. Prefix/suffix structure is learned. Merging order-12 prefix/suffix neighbours
   at .99 cosine saves 1.34% of n-gram storage after 2k training steps and 41.49%
   after 32k ([report](evidence/tree_node_quality_evidence_20261109/README.md)).
3. Duplicate rows, not compression, carry the lossless saving. On zero-initialized
   classifier tables, byte dedup + Zstd saves about 84% but made host lookups
   29–79× slower in the deployment grids
   ([report](evidence/controlled_deployment_results_20261112.md)). Profiling
   showed the cost is block decompression. Dedup without compression saves
   85.0–85.8% (vs 85.7–86.6% with Zstd). On those zero-initialized tables,
   median end-to-end latency on the GPU inference path was 1.14–1.23× the raw
   mmap baseline, with identical logits
   ([profile](evidence/host_query_profile_20261112/README.md)). Without
   duplicates (uniform initialization) compression saves only 8–9%; raw is better.
   This is a property of word tables over documents, not of n-gram memories in
   general: on token n-grams over a text stream the repeat fraction is higher but
   most of it is keys seen in a single window, which a count threshold removes
   anyway ([token-level check](evidence/token_ngram_duplicates_20261115/README.md)).
4. Construction fits in small memory. Disk-backed building cuts peak RSS from
   3.1 GiB to 95 MiB for the same output bytes, at 5× the build time
   ([report](evidence/external_incidence_evidence_20261102/README.md)).

All ~45 reports, grouped by question, are listed in the [evidence index](evidence/README.md).

## Applications

| Application | Guide |
| --- | --- |
| FastText word embeddings | [prepare → train → export → query](docs/guides/fasttext_native_bundle.md) |
| Engram LLM memory | [official demo and factory](docs/guides/engram_quickstart.md) |
| TinyEngram / Qwen | [checkpoint export and decode](evidence/tinyengram_qwen_evidence_20261030/README.md) |
| CPU news classification | [AG News](docs/guides/news_classifier_app.md) · [open-vocabulary hybrids](docs/guides/news_shift_app.md) |

## Repository layout

| Path | Contents |
| --- | --- |
| `native/` | C engine (`meft_rows.c`) and structural bridge |
| `ngram_store/`, `meft_memory/` | Python package and CLI |
| [`tools/`](tools/README.md) | 22 runtime modules and the experiment scripts behind `evidence/` |
| `src/`, `mylib/` | FastText-derived C++ trainer/exporter and DATrie libraries (Linux x86-64) |
| `tests/`, `examples/`, `benchmarks/` | Tests, runnable examples, benchmark configs |
| [`docs/`](docs/index.md) | Guides, roadmap, history |
| [`evidence/`](evidence/README.md) | Experiment protocols, results and verifiers |

The C engine and wheel run on Linux and macOS; the DATrie bridge and FastText
facade need Linux x86-64. Tables are read-only at serving time. Runtime details
are in the [C ABI guide](docs/guides/native_ngram_memory.md); what comes next is
in the [roadmap](docs/roadmap.md).

## From the paper to now

NGramStore started as me_fasttext, a 2017 FastText prototype written up in
[arXiv:2506.01254](https://arxiv.org/abs/2506.01254). It gave every subword
n-gram an exact DATrie ID instead of a hash bucket, trained one row per n-gram,
and after training merged similar rows and compacted the table, in the spirit of
a mark-compact collector. Each part has since been tested on its own:

| Idea in the paper | What the experiments show |
| --- | --- |
| Exact IDs instead of hash buckets | Pays off when the task stores many per-key facts: +0.41–4.05 pp at 20,877 knowledge edits on frozen Qwen, mixed at 1,024 ([result 1](#results)) |
| Prefix/suffix neighbours can share rows | They become similar with training: 1.34% saving after 2k steps, 41.49% after 32k ([result 2](#results)) |
| Compact the table after training | With pooled reads and zero initialization, training itself leaves rows byte-identical; storing each distinct row once, uncompressed, saves 85% and serves near raw speed ([result 3](#results)) |
| Extend to LLM n-gram memory | Engine and adapters work for Engram, TinyEngram and Qwen. The size savings do not carry over to token n-grams ([token-level check](evidence/token_ngram_duplicates_20261115/README.md)) |

The engine itself was rebuilt. Old `meft_memory` imports, `meft-*` commands and
file formats still work ([compatibility](docs/guides/legacy_fasttext.md),
[documents from the paper's period](docs/history/README.md)).

## Citing and contributing

Cite the software through [`CITATION.cff`](CITATION.cff) with the commit you used
([citation guide](docs/guides/citation_guide.md)). Benchmark results and
integration reports are welcome; see [CONTRIBUTING](CONTRIBUTING.md).

## License

MIT. Bundled FastText sources keep their original notices. See [LICENSE](LICENSE).
