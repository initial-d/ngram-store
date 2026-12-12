# Physical-row locality protocol

Rebuild the frozen AG News FP32 table from the v0.6.0 benchmark. Give each
byte-identical group one physical row. Compare first occurrence, a seeded
uniform permutation of physical rows, and descending training frequency
aggregated across aliases. Use first-occurrence physical ID to break frequency
ties. Build all three orders as raw blocks and as zlib blocks with raw fallback.
Fix block width at 64 rows. The first-occurrence raw forwarding map defines the
reference groups. No held-out queries enter the layout construction.

Use every fourth document of the fixed 512-document held-out trace, preserving
query order and repeated IDs. Compare batch 1 and 32. The raw reader has no
decoded-block cache. Each zlib layout is tested at 0 and 4 MiB of decoded-block
cache. The benchmark compares all nine layout/cache combinations using
`NativeRows.gather_array` and preallocated outputs on one pinned CPU core per
run. Verify the entire reconstructed table before timing, warm the request
stream once, rotate and reverse variant order, and retain untrimmed samples.
Run four passes for batch 1 and eight passes for batch 32. Repeat on a second
physical core, sequentially, using the same artifacts.

Record bytes on disk, native logical blocks, actual decompressions, bytes fed
to and produced by decoders, and request p50/p95. These are warm-file-page CPU
gather timings. Block counts are native reader counters. No kernel page faults,
storage reads, pooling, or GPU work are timed. Layout changes leave original
IDs, exact rows, and model parameters intact.
