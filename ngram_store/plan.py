"""Choose a native layout for a frozen float table from its duplicate rows.

Lookups on compressed blocks decode whole blocks, which is slow when the IDs of
one query are scattered (see evidence/host_query_profile_20261112). Layouts that
store rows uncompressed only copy bytes. So the planner first looks for byte
duplicates, which save space without any decoding, and only suggests block
compression when the caller asks to optimize for size.
"""
import math
import shlex
from pathlib import Path

HEADER_BYTES = 56          # MEFTNAT1 header
DESCRIPTOR_BYTES = 32      # per block
MAP_BYTES_PER_ROW = 8      # forwarding map, present when deduplicating
UNCOMPRESSED_BLOCK_ROWS = 256
COMPRESSED_BLOCK_ROWS = 256


def _row_hashes(source, row_bytes, chunk_rows):
    """64-bit FNV-style hash of every row, computed in chunks."""
    import numpy as np
    rows = source.stat().st_size // row_bytes
    table = np.memmap(source, dtype=np.uint8, mode="r", shape=(rows, row_bytes))
    words = -(-row_bytes // 8)
    hashes = np.empty(rows, dtype=np.uint64)
    prime, basis = np.uint64(1099511628211), np.uint64(14695981039346656037)
    with np.errstate(over="ignore"):
        for begin in range(0, rows, chunk_rows):
            part = np.asarray(table[begin:begin + chunk_rows])
            if row_bytes % 8:
                padded = np.zeros((len(part), words * 8), dtype=np.uint8)
                padded[:, :row_bytes] = part
                part = padded
            columns = part.view("<u8")
            h = np.full(len(part), basis, dtype=np.uint64)
            for j in range(words):
                h ^= columns[:, j]
                h *= prime
            h ^= h >> np.uint64(29)
            h *= np.uint64(0xBF58476D1CE4E5B9)
            h ^= h >> np.uint64(32)
            hashes[begin:begin + len(part)] = h
    return table, hashes


def _duplicate_groups(representatives):
    """How the duplicate rows are distributed across groups.

    A table can save the same bytes in two very different ways: many small
    groups (duplicates spread over the table) or a few huge ones (one group
    swallowing a large part of it). The distinction matters because a single
    dominant group usually means the duplicated rows carry no per-key
    information, which is a property of training, not of the layout.
    """
    import numpy as np
    _, counts = np.unique(np.asarray(representatives, dtype=np.int64), return_counts=True)
    sizes = np.sort(counts)[::-1]
    rows = int(len(representatives))
    within = sizes - 1                       # rows saved per group
    total = int(within.sum())
    buckets = [(2, 2), (3, 4), (5, 16), (17, 256), (257, 1 << 62)]
    labels = ["2", "3-4", "5-16", "17-256", "257+"]
    grouped = [(within[(sizes >= lo) & (sizes <= hi)].sum()) for lo, hi in buckets]
    top = int(sizes[0]) if len(sizes) else 0
    return {
        "groups": int(len(sizes)),
        "largest_group": top,
        "rows_in_largest_group": round(top / rows, 6) if rows else 0.0,
        "saved_by_group_size": dict(zip(labels, [round(g / total, 4) if total else 0.0 for g in grouped])),
        "top_10_groups_share_of_saving": round(float(within[:10].sum() / total), 4) if total else 0.0,
    }


def _uncompressed_bytes(rows, unique, row_bytes, deduplicate):
    blocks = math.ceil(unique / UNCOMPRESSED_BLOCK_ROWS)
    return (HEADER_BYTES + (MAP_BYTES_PER_ROW * rows if deduplicate else 0)
            + DESCRIPTOR_BYTES * blocks + unique * row_bytes)


def _compression_ratio(table, hashes, row_bytes, codec, sample_blocks, distinct, seed):
    """Estimated compressed/raw ratio of 256-row blocks, from a sample."""
    import numpy as np
    from meft_memory._runtime.block_compression import compressor
    encode = compressor(codec)
    rng = np.random.default_rng(seed)
    rows = len(hashes)
    if distinct:   # blocks of distinct rows, as stored after deduplication
        picked = rng.choice(rows, size=min(rows, sample_blocks * COMPRESSED_BLOCK_ROWS * 2), replace=False)
        _, first = np.unique(hashes[picked], return_index=True)
        picked = np.sort(picked[first])[:sample_blocks * COMPRESSED_BLOCK_ROWS]
        groups = [picked[i:i + COMPRESSED_BLOCK_ROWS] for i in range(0, len(picked), COMPRESSED_BLOCK_ROWS)]
    else:          # contiguous blocks, as stored without deduplication
        starts = rng.choice(max(1, rows - COMPRESSED_BLOCK_ROWS + 1), size=min(sample_blocks, rows), replace=False)
        groups = [np.arange(s, min(s + COMPRESSED_BLOCK_ROWS, rows)) for s in starts]
    raw = stored = 0
    for group in groups:
        block = np.ascontiguousarray(table[group]).tobytes()
        raw += len(block)
        stored += min(len(block), len(encode(block)))
    return stored / raw if raw else 1.0


def _read_trace(trace, rows):
    """Read original row IDs from a whitespace-separated query trace."""
    if trace is None:
        return None
    values = []
    for token in Path(trace).read_text().split():
        try:
            value = int(token)
        except ValueError as exc:
            raise ValueError("query trace must contain integer row IDs") from exc
        if value < 0 or value >= rows:
            raise ValueError("query trace contains an out-of-range row ID")
        values.append(value)
    if not values:
        raise ValueError("query trace must contain at least one row ID")
    return values


def _read_trace_bags(trace, rows):
    """Read a JSON list of query batches, preserving batch boundaries."""
    import json
    if trace is None:
        return None
    value = json.loads(Path(trace).read_text())
    if not isinstance(value, list) or not value or any(not isinstance(batch, list) or not batch for batch in value):
        raise ValueError("trace-bags must be a nonempty JSON list of nonempty ID lists")
    result = []
    for batch in value:
        checked = []
        for row in batch:
            if type(row) is not int or row < 0 or row >= rows:
                raise ValueError("trace-bags contains an out-of-range row ID")
            checked.append(row)
        result.append(checked)
    return result


def _trace_metrics(trace_ids, representatives, block_rows=UNCOMPRESSED_BLOCK_ROWS):
    """Estimate row and block reuse for a layout under one query trace."""
    original = set(trace_ids)
    physical = {int(representatives[row]) for row in trace_ids}
    blocks = {row // block_rows for row in physical}
    return {
        "trace_queries": len(trace_ids),
        "trace_unique_rows": len(original),
        "trace_physical_rows": len(physical),
        "trace_blocks_touched": len(blocks),
        "trace_rows_per_block": round(len(physical) / len(blocks), 6) if blocks else 0.0,
    }


def _batch_trace_metrics(batches, representatives, block_rows):
    """Measure the physical working set of each query batch."""
    import numpy as np
    blocks_per_batch = []
    rows_per_batch = []
    for batch in batches:
        physical = {int(representatives[row]) for row in batch}
        rows_per_batch.append(len(physical))
        blocks_per_batch.append(len({row // block_rows for row in physical}))
    percentiles = np.percentile(np.asarray(blocks_per_batch, dtype=np.float64), [50, 95])
    return {
        "batch_queries": len(batches),
        "batch_p50_blocks": float(percentiles[0]),
        "batch_p95_blocks": float(percentiles[1]),
        "batch_mean_blocks": round(float(np.mean(blocks_per_batch)), 6),
        "batch_max_blocks": max(blocks_per_batch),
        "batch_mean_unique_rows": round(float(np.mean(rows_per_batch)), 6),
        "batch_total_unique_rows": len({row for batch in batches for row in batch}),
    }


def _exact_representatives(table, hashes):
    """Assign first-occurrence physical IDs while resolving hash collisions."""
    import numpy as np
    representatives = np.empty(len(hashes), dtype=np.int64)
    by_hash = {}
    unique = 0
    for row, value in enumerate(hashes.tolist()):
        entry = by_hash.get(value)
        if entry is None:
            by_hash[value] = (row, unique)
            representatives[row] = unique
            unique += 1
            continue
        if isinstance(entry, tuple):
            candidates = [entry]
        else:
            candidates = entry
        match = None
        for representative_row, physical in candidates:
            if np.array_equal(table[row], table[representative_row]):
                match = physical
                break
        if match is None:
            match = unique
            unique += 1
            if isinstance(entry, tuple):
                by_hash[value] = [entry, (row, match)]
            else:
                entry.append((row, match))
        representatives[row] = match
    return representatives, unique


def plan_layout(source, dim, *, output="OUTPUT", dtype_bytes=4, prefer="speed", codec="zstd",
                sample_blocks=64, chunk_rows=1 << 18, seed=0, trace=None, trace_bags=None,
                max_block_bytes=None):
    """Return size estimates for candidate layouts and a recommendation."""
    if prefer not in ("speed", "size", "latency"):
        raise ValueError("prefer must be speed, size or latency")
    if type(dim) is not int or dim <= 0:
        raise ValueError("dim must be a positive integer")
    if max_block_bytes is not None and (type(max_block_bytes) is not int or max_block_bytes <= 0):
        raise ValueError("max_block_bytes must be a positive integer")
    source = Path(source)
    row_bytes = dim * dtype_bytes
    rows, tail = divmod(source.stat().st_size, row_bytes)
    if not rows or tail:
        raise ValueError("input must contain nonempty complete rows of dim values")
    import numpy as np
    table, hashes = _row_hashes(source, row_bytes, chunk_rows)
    representatives, unique = _exact_representatives(table, hashes)
    if trace is not None and trace_bags is not None:
        raise ValueError("trace and trace_bags are mutually exclusive")
    trace_ids = _read_trace(trace, rows)
    trace_batches = _read_trace_bags(trace_bags, rows)
    raw_bytes = rows * row_bytes
    block_rows = min(UNCOMPRESSED_BLOCK_ROWS,
                     max(1, max_block_bytes // row_bytes)) if max_block_bytes else UNCOMPRESSED_BLOCK_ROWS
    block_bytes = block_rows * row_bytes
    base = ["ngram-store", "pack", f"--input={source}", "--dim", str(dim),
            f"--output={output}", "--no-compress", "--max-block-bytes", str(block_bytes)]
    candidates = [
        {"layout": "raw", "lookup": "copy", "bytes": _uncompressed_bytes(rows, rows, row_bytes, False),
         "block_rows": block_rows,
         "command": shlex.join(base)},
        {"layout": "dedup", "lookup": "copy", "bytes": _uncompressed_bytes(rows, unique, row_bytes, True),
         "block_rows": block_rows,
         "command": shlex.join([*base, "--deduplicate"])},
    ]
    if trace_ids is not None:
        for candidate, mapping in ((candidates[0], np.arange(rows, dtype=np.int64)),
                                   (candidates[1], representatives)):
            candidate.update(_trace_metrics(trace_ids, mapping, block_rows))
            candidate["trace_layout"] = "original" if candidate["layout"] == "raw" else "deduplicated"
    if trace_batches is not None:
        for candidate, mapping in ((candidates[0], np.arange(rows, dtype=np.int64)),
                                   (candidates[1], representatives)):
            candidate.update(_batch_trace_metrics(trace_batches, mapping, block_rows))
            candidate["trace_layout"] = "original" if candidate["layout"] == "raw" else "deduplicated"
    if prefer == "size":
        try:
            generic = _compression_ratio(table, hashes, row_bytes, codec, sample_blocks, False, seed)
            distinct = _compression_ratio(table, hashes, row_bytes, codec, sample_blocks, True, seed)
        except ValueError:
            codec = "zlib"
            generic = _compression_ratio(table, hashes, row_bytes, codec, sample_blocks, False, seed)
            distinct = _compression_ratio(table, hashes, row_bytes, codec, sample_blocks, True, seed)
        blocks = lambda n: DESCRIPTOR_BYTES * math.ceil(n / COMPRESSED_BLOCK_ROWS)
        candidates += [
            {"layout": codec, "lookup": "decode", "estimated": True,
             "bytes": int(HEADER_BYTES + blocks(rows) + rows * row_bytes * generic),
             "note": "Python API only: pack_native(..., deduplicate=False, codec='%s')" % codec},
            {"layout": "dedup+" + codec, "lookup": "decode", "estimated": True,
             "bytes": int(HEADER_BYTES + MAP_BYTES_PER_ROW * rows + blocks(unique) + unique * row_bytes * distinct),
             "note": "Python API only: pack_native(..., deduplicate=True, codec='%s')" % codec},
        ]
    for c in candidates:
        c["saving_vs_source"] = round(1 - c["bytes"] / raw_bytes, 6)
    if trace_ids is not None and prefer == "size":
        for candidate in candidates[-2:]:
            candidate.update(_trace_metrics(
                trace_ids,
                representatives if candidate["layout"].startswith("dedup+") else np.arange(rows, dtype=np.int64)))
            candidate["trace_layout"] = "deduplicated" if candidate["layout"].startswith("dedup+") else "original"
    if prefer == "size":
        pool = candidates
    elif prefer == "latency" and trace_ids is not None:
        pool = [c for c in candidates if c["lookup"] == "copy"]
    else:
        pool = [c for c in candidates if c["lookup"] == "copy"]
    if prefer == "latency" and trace_ids is None and trace_batches is None:
        raise ValueError("latency preference requires --trace or --trace-bags")
    if prefer == "latency":
        metric = "batch_p95_blocks" if trace_batches is not None else "trace_blocks_touched"
        best = min(pool, key=lambda c: (c[metric], c["bytes"]))
    else:
        best = min(pool, key=lambda c: c["bytes"])
    if prefer == "latency":
        if trace_batches is not None:
            reason = ("The selected layout has a batch p95 of %.1f physical blocks. "
                      "This is a workload estimate for uncompressed copy-only layouts; "
                      "validate p50/p95 latency on the target runtime." % best["batch_p95_blocks"])
        else:
            reason = ("The query trace touches %d physical blocks in the selected layout. "
                      "This is a workload estimate for uncompressed copy-only layouts; "
                      "validate p50/p95 latency on the target runtime." % best["trace_blocks_touched"])
    elif best["layout"] == "raw":
        reason = ("Few duplicate rows: deduplication would not pay for its row map. "
                  "Keep the table uncompressed (or serve the float file with mmap).")
    elif best["layout"] == "dedup":
        reason = ("%.1f%% of rows are duplicates. Deduplication saves space and lookups "
                  "still copy rows without decoding." % (100 * (1 - unique / rows)))
    else:
        reason = ("Smallest estimated size. Lookups decode whole blocks and can be much "
                  "slower than raw on scattered IDs; measure on your trace.")
    return {"rows": rows, "row_bytes": row_bytes, "source_bytes": raw_bytes, "unique_rows": unique,
            "duplicate_fraction": round(1 - unique / rows, 6), "prefer": prefer,
            "duplicates": _duplicate_groups(representatives),
            "candidates": candidates, "recommended": best["layout"], "reason": reason,
            "trace": str(trace) if trace is not None else None,
            "trace_bags": str(trace_bags) if trace_bags is not None else None,
            "note": "Unique rows are counted with a 64-bit row hash; pack verifies every row. "
                    "Trace metrics estimate physical blocks before packing."}
