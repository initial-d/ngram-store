# Pooling placement by request shape

Freeze the same AG News classifier, release wheel, row bytes, and original ID
stream as the v0.6.0 host-pooling experiment. Form fixed-length bags from
deterministic contiguous spans of that held-out ID stream. Select ten spans per
cell and reuse them across paths. This regroups real IDs to vary request shape.
Measure from prepared IDs to CPU logits. Tokenization and ID mapping are outside
timing, and regrouped bags have no task-accuracy interpretation.

The grid crosses batch sizes 1, 8, 32, and 128 with 1, 8, 32, 128, and 256 rows
per bag. Compare these paths in every cell:

- Raw mmap gather with CUDA mean pooling.
- Raw mmap gather with NumPy host mean pooling.
- NGramStore gather with CUDA mean pooling.
- NGramStore host pooling with default bounded row staging.
- NGramStore host pooling with direct mmap fusion.

Fix host pool chunk size to 4,096, disable the native cache, and reuse readers
within each cell. Use two warm-up passes, then five rounds with ten calls per
path per round. Alternate rotated forward and reverse path orders. Shuffle the
cell order with a fixed seed. Run the full grid on two A800 devices on the same
host. Report p50/p95 per cell, actual input tensor bytes, native row-staging
capacity, pooled-feature and logit agreement, and untrimmed request samples.
Input bytes cover FP32 rows plus int64 lengths on CUDA-pool paths, and one FP32
mean per bag on host-pool paths. They exclude returned logits and driver
traffic. The row-staging counter excludes query scratch, output, and process RSS.

All paths accumulate in FP64, round the mean to FP32, and use the same FP64 GPU
head with FP32 output. Compare each timed output with the raw mmap CUDA reference
at `rtol=1e-6, atol=2e-6` and require identical predictions. Also compare pooled
vectors during warm-up. Analyze whether each method wins at p50 on both devices,
and retain cells where replica ordering differs. Do not infer a universal
threshold or compare these timings with the previous full text-to-logits runs.
