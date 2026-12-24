"""Choose a native layout for a frozen float table from its duplicate rows.

Lookups on compressed blocks decode whole blocks, which is slow when the IDs of
one query are scattered (see evidence/host_query_profile_20261112). Layouts that
store rows uncompressed only copy bytes. So the planner first looks for byte
duplicates, which save space without any decoding, and only suggests block
compression when the caller asks to optimize for size.
"""
import math
import json
import hashlib
import shlex
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

HEADER_BYTES = 56          # MEFTNAT1 header
DESCRIPTOR_BYTES = 32      # per block
MAP_BYTES_PER_ROW = 8      # forwarding map, present when deduplicating
UNCOMPRESSED_BLOCK_ROWS = 256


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


def _uncompressed_bytes(rows, unique, row_bytes, deduplicate, block_rows):
    blocks = math.ceil(unique / block_rows)
    return (HEADER_BYTES + (MAP_BYTES_PER_ROW * rows if deduplicate else 0)
            + DESCRIPTOR_BYTES * blocks + unique * row_bytes)


def _compression_ratio(table, order, block_rows, encode, sample_blocks, seed):
    """Sample aligned physical blocks, including the partial final block."""
    import numpy as np
    count = math.ceil(len(order) / block_rows)
    picked = np.random.default_rng(seed).choice(count, min(count, sample_blocks), replace=False)
    raw = stored = 0
    for index in picked:
        start = int(index) * block_rows
        block = table[order[start:start + block_rows]].tobytes()
        raw += len(block)
        stored += min(len(block), len(encode(block)))
    return stored / raw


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


def _batch_counts(batch, mapping, block_rows):
    physical = {int(mapping[row]) for row in batch}
    return len(physical), len({row // block_rows for row in physical})


def _workload_row_order(batches, representatives, rows):
    """Place frequently accessed representative rows in physical order.

    Every original ID remains in the permutation. Representatives are ordered
    by descending batch frequency, aliases immediately follow their first
    representative, and untouched rows retain original order.
    """
    from collections import Counter, defaultdict
    frequency = Counter(int(representatives[row]) for batch in batches for row in batch)
    cooccurrence = Counter()
    for batch in batches:
        unique = sorted({int(representatives[row]) for row in batch})
        for left, right in zip(unique, unique[1:]):
            cooccurrence[(left, right)] += 1
            cooccurrence[(right, left)] += 1
    aliases = defaultdict(list)
    for original, representative in enumerate(representatives):
        aliases[int(representative)].append(original)
    remaining = set(aliases)
    representatives_in_order = []
    while remaining:
        if not representatives_in_order:
            current = min(remaining, key=lambda rep: (-frequency[rep], rep))
        else:
            previous = representatives_in_order[-1]
            current = min(remaining, key=lambda rep: (-cooccurrence[(previous, rep)],
                                                      -frequency[rep], rep))
        representatives_in_order.append(current)
        remaining.remove(current)
    return [original for rep in representatives_in_order for original in aliases[rep]]


def _ordered_representatives(representatives, row_order):
    position = {}
    for original in row_order:
        representative = int(representatives[original])
        position.setdefault(representative, len(position))
    return [position[int(rep)] for rep in representatives]


def _batch_trace_metrics(batches, representatives, block_rows):
    """Measure the physical working set of each query batch."""
    import numpy as np
    blocks_per_batch = []
    rows_per_batch = []
    for batch in batches:
        physical, blocks = _batch_counts(batch, representatives, block_rows)
        rows_per_batch.append(physical)
        blocks_per_batch.append(blocks)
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
                max_block_bytes=None, emit_row_order=None):
    """Return size estimates for candidate layouts and a recommendation."""
    report, _, _, _ = _plan(source, dim, output=output, dtype_bytes=dtype_bytes, prefer=prefer,
                            codec=codec, sample_blocks=sample_blocks, chunk_rows=chunk_rows,
                            seed=seed, trace=trace, trace_bags=trace_bags, max_block_bytes=max_block_bytes,
                            emit_row_order=emit_row_order)
    return report


def _plan(source, dim, *, output="OUTPUT", dtype_bytes=4, prefer="speed", codec="zstd",
                sample_blocks=64, chunk_rows=1 << 18, seed=0, trace=None, trace_bags=None,
                max_block_bytes=None, emit_row_order=None):
    from meft_memory._runtime.native_row_store import resolve_block_rows
    if prefer not in ("speed", "size", "latency"):
        raise ValueError("prefer must be speed, size or latency")
    if type(dim) is not int or dim <= 0:
        raise ValueError("dim must be a positive integer")
    for name, value in (("dtype_bytes", dtype_bytes), ("sample_blocks", sample_blocks),
                        ("chunk_rows", chunk_rows)):
        if type(value) is not int or value <= 0:
            raise ValueError(name + " must be a positive integer")
    block_rows = resolve_block_rows(dim * dtype_bytes, UNCOMPRESSED_BLOCK_ROWS, max_block_bytes)
    source = Path(source)
    row_bytes = dim * dtype_bytes
    rows, tail = divmod(source.stat().st_size, row_bytes)
    if not rows or tail:
        raise ValueError("input must contain nonempty complete rows of dim values")
    import numpy as np
    if trace is not None and trace_bags is not None:
        raise ValueError("trace and trace_bags are mutually exclusive")
    trace_ids = _read_trace(trace, rows)
    trace_batches = _read_trace_bags(trace_bags, rows)
    if prefer == "latency" and trace_ids is None and trace_batches is None:
        raise ValueError("latency preference requires --trace or --trace-bags")
    table, hashes = _row_hashes(source, row_bytes, chunk_rows)
    representatives, unique = _exact_representatives(table, hashes)
    raw_bytes = rows * row_bytes
    block_bytes = block_rows * row_bytes
    base = ["ngram-store", "pack", f"--input={source}", "--dim", str(dim),
            f"--output={output}", "--no-compress", "--max-block-bytes", str(block_bytes)]
    candidates = [
        {"layout": "raw", "lookup": "copy", "bytes": _uncompressed_bytes(rows, rows, row_bytes, False, block_rows),
         "block_rows": block_rows,
         "command": shlex.join(base)},
        {"layout": "dedup", "lookup": "copy", "bytes": _uncompressed_bytes(rows, unique, row_bytes, True, block_rows),
         "block_rows": block_rows,
         "command": shlex.join([*base, "--deduplicate"])},
    ]
    if trace_ids is not None:
        for candidate, mapping in ((candidates[0], range(rows)),
                                   (candidates[1], representatives)):
            candidate.update(_trace_metrics(trace_ids, mapping, block_rows))
            candidate["trace_layout"] = "original" if candidate["layout"] == "raw" else "deduplicated"
    if trace_batches is not None:
        for candidate, mapping in ((candidates[0], range(rows)),
                                   (candidates[1], representatives)):
            candidate.update(_batch_trace_metrics(trace_batches, mapping, block_rows))
            candidate["trace_layout"] = "original" if candidate["layout"] == "raw" else "deduplicated"
    workload_batches = trace_batches if trace_batches is not None else ([trace_ids] if trace_ids is not None else None)
    row_order_path = None
    row_order = None
    workload_order_report = None
    if workload_batches is not None:
        ordered_preview = _workload_row_order(workload_batches, representatives, rows)
        ordered_preview_mapping = _ordered_representatives(representatives, ordered_preview)
        if trace_batches is not None:
            baseline = _batch_trace_metrics(trace_batches, representatives, block_rows)
            ordered_metrics = _batch_trace_metrics(trace_batches, ordered_preview_mapping, block_rows)
            workload_order_report = {
                "baseline_p95_blocks": baseline["batch_p95_blocks"],
                "ordered_p95_blocks": ordered_metrics["batch_p95_blocks"],
                "baseline_mean_blocks": baseline["batch_mean_blocks"],
                "ordered_mean_blocks": ordered_metrics["batch_mean_blocks"],
            }
        else:
            baseline = _trace_metrics(trace_ids, representatives, block_rows)
            ordered_metrics = _trace_metrics(trace_ids, ordered_preview_mapping, block_rows)
            workload_order_report = {
                "baseline_blocks_touched": baseline["trace_blocks_touched"],
                "ordered_blocks_touched": ordered_metrics["trace_blocks_touched"],
                "baseline_rows_per_block": baseline["trace_rows_per_block"],
                "ordered_rows_per_block": ordered_metrics["trace_rows_per_block"],
            }
        workload_order_report["block_reduction"] = round(
            1 - workload_order_report["ordered_p95_blocks" if trace_batches is not None else "ordered_blocks_touched"] /
            workload_order_report["baseline_p95_blocks" if trace_batches is not None else "baseline_blocks_touched"], 6
        ) if workload_order_report["baseline_p95_blocks" if trace_batches is not None else "baseline_blocks_touched"] else 0.0
    if emit_row_order is not None:
        if workload_batches is None:
            raise ValueError("emit_row_order requires --trace or --trace-bags")
        row_order = ordered_preview
        row_order_path = Path(emit_row_order)
        row_order_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = row_order_path.with_name(row_order_path.name + ".tmp")
        temporary.write_text(json.dumps(row_order, separators=(",", ":")) + "\n")
        temporary.replace(row_order_path)
        ordered_mapping = _ordered_representatives(representatives, row_order)
        ordered = {"layout": "dedup-trace-order", "lookup": "copy",
                   "bytes": candidates[1]["bytes"], "block_rows": block_rows,
                   "row_order": str(row_order_path),
                   "row_order_sha256": hashlib.sha256(
                       json.dumps(row_order, separators=(",", ":")).encode()).hexdigest(),
                   "command": shlex.join([*base, "--deduplicate",
                                           f"--row-order={row_order_path}"])}
        if trace_ids is not None:
            ordered.update(_trace_metrics(trace_ids, ordered_mapping, block_rows))
            ordered["trace_layout"] = "deduplicated-reordered"
        if trace_batches is not None:
            ordered.update(_batch_trace_metrics(trace_batches, ordered_mapping, block_rows))
            ordered["trace_layout"] = "deduplicated-reordered"
    if prefer == "size":
        from meft_memory._runtime.block_compression import compressor
        try:
            encode = compressor(codec)
        except ValueError:
            codec = "zlib"
            encode = compressor(codec)
        first = np.sort(np.unique(representatives, return_index=True)[1])
        generic = _compression_ratio(table, range(rows), block_rows, encode, sample_blocks, seed)
        distinct = _compression_ratio(table, first, block_rows, encode, sample_blocks, seed)
        blocks = lambda n: DESCRIPTOR_BYTES * math.ceil(n / block_rows)
        candidates += [
            {"layout": codec, "lookup": "decode", "estimated": True,
             "bytes": int(HEADER_BYTES + blocks(rows) + rows * row_bytes * generic),
             "note": "Python API only: pack_native(..., deduplicate=False, codec='%s', block_rows=%d)" % (codec, block_rows)},
            {"layout": "dedup+" + codec, "lookup": "decode", "estimated": True,
             "bytes": int(HEADER_BYTES + MAP_BYTES_PER_ROW * rows + blocks(unique) + unique * row_bytes * distinct),
             "note": "Python API only: pack_native(..., deduplicate=True, codec='%s', block_rows=%d)" % (codec, block_rows)},
        ]
        # Compression preserves physical order and block boundaries.
        for plain, compressed in zip(candidates[:2], candidates[2:]):
            compressed.update({k: v for k, v in plain.items()
                               if k.startswith(("trace_", "batch_")) or k == "block_rows"})
    if row_order is not None:
        candidates.insert(2, ordered)
    for c in candidates:
        c["saving_vs_source"] = round(1 - c["bytes"] / raw_bytes, 6)
    pool = candidates if prefer == "size" else candidates[:3] if row_order is not None else candidates[:2]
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
    report = {"rows": rows, "row_bytes": row_bytes, "source_bytes": raw_bytes, "unique_rows": unique,
            "duplicate_fraction": round(1 - unique / rows, 6), "prefer": prefer,
            "duplicates": _duplicate_groups(representatives),
            "candidates": candidates, "recommended": best["layout"], "reason": reason,
            "trace": str(trace) if trace is not None else None,
            "trace_bags": str(trace_bags) if trace_bags is not None else None,
            "row_order": str(row_order_path) if row_order_path is not None else None,
            "row_order_sha256": candidates[2].get("row_order_sha256") if row_order is not None else None,
            "workload_order": workload_order_report,
            "note": "Row identity is verified bytewise within hash buckets. "
                    "Trace metrics estimate physical blocks before packing."}
    return report, table, trace_batches, representatives


def calibrate_layouts(source, dim, trace_bags, native_library=None, *, repeats=3,
                      max_block_bytes=None):
    """Check the plan and time paired, warmed NativeRows.rows calls."""
    import numpy as np
    from . import NativeRows
    from .cli import pack_store, sha256

    if type(repeats) is not int or repeats <= 0:
        raise ValueError("repeats must be a positive integer")
    if trace_bags is None:
        raise ValueError("calibration requires trace_bags")
    source_hash = sha256(source)
    trace_hash = sha256(trace_bags)
    plan, table, batches, representatives = _plan(
        source, dim, prefer="latency", trace_bags=trace_bags, max_block_bytes=max_block_bytes)
    if sha256(trace_bags) != trace_hash:
        raise ValueError("trace changed during planning")
    mappings = {"raw": range(len(table)), "dedup": representatives}
    row_order = _workload_row_order(batches, representatives, len(table))
    mappings["dedup-trace-order"] = _ordered_representatives(representatives, row_order)
    order = tuple(mappings)
    timings = {name: [] for name in order}
    reads = {name: [] for name in order}
    paired_deltas = []
    layouts = {}
    with tempfile.TemporaryDirectory(prefix="ngram-calibrate-") as tmp, ExitStack() as stack:
        handles = {}
        for candidate in plan["candidates"]:
            name = candidate["layout"]
            bundle = Path(tmp) / name
            width = candidate["block_rows"]
            metadata = pack_store(source, bundle, dim, native_library=native_library,
                                  deduplicate=name == "dedup", compress=False,
                                  max_block_bytes=width * plan["row_bytes"])
            storage = metadata["storage"]
            if (metadata["source_sha256"] != source_hash or storage["block_rows"] != width
                    or storage["artifact_bytes"] != candidate["bytes"]):
                raise ValueError(f"{name} artifact differs from plan")
            handles[name] = stack.enter_context(NativeRows(bundle / "table.men", native_library,
                                                           cache_bytes=0))
            layouts[name] = {"artifact_bytes": storage["artifact_bytes"], "block_rows": width,
                             "predicted_p95_blocks": candidate["batch_p95_blocks"]}
        bundle = Path(tmp) / "dedup-trace-order"
        metadata = pack_store(source, bundle, dim, native_library=native_library,
                              deduplicate=True, compress=False,
                              max_block_bytes=plan["candidates"][1]["block_rows"] * plan["row_bytes"],
                              row_order=row_order)
        storage = metadata["storage"]
        if metadata["source_sha256"] != source_hash:
            raise ValueError("trace-ordered artifact changed source hash")
        handles["dedup-trace-order"] = stack.enter_context(
            NativeRows(bundle / "table.men", native_library, cache_bytes=0))
        layout_mapping = mappings["dedup-trace-order"]
        layouts["dedup-trace-order"] = {"artifact_bytes": storage["artifact_bytes"],
                                        "block_rows": storage["block_rows"],
                                        "predicted_p95_blocks": _batch_trace_metrics(
                                            batches, layout_mapping, storage["block_rows"])["batch_p95_blocks"]}

        # One untimed pass warms both mappings. Alternate first position across
        # batches and rounds. Check both results outside the timed intervals.
        for run in range(-1, repeats):
            for index, batch in enumerate(batches):
                outputs = {}
                elapsed_by_name = {}
                for name in (order if (run + index) % 2 == 0 else order[::-1]):
                    handle = handles[name]
                    start = time.perf_counter_ns()
                    result = handle.rows(batch)
                    elapsed = time.perf_counter_ns() - start
                    outputs[name] = result
                    del result
                    elapsed_by_name[name] = elapsed
                    if run >= 0:
                        timings[name].append(elapsed)
                if run >= 0:
                    paired_deltas.append((elapsed_by_name["raw"] - elapsed_by_name["dedup"]) / 1e6)
                expected = table[batch].tobytes()
                for name, handle in handles.items():
                    predicted = _batch_counts(batch, mappings[name], layouts[name]["block_rows"])[1]
                    actual = handle.last_block_reads
                    if outputs[name] != expected:
                        raise ValueError(f"{name} batch {index} changed row bytes")
                    if actual != predicted or handle.last_decompressions:
                        raise ValueError(f"{name} batch {index} expected {predicted} block reads, "
                                         f"observed {actual} with {handle.last_decompressions} decodes")
                    if run == 0:
                        reads[name].append(actual)
    if sha256(source) != source_hash:
        raise ValueError("source changed during calibration")
    total_ids = sum(map(len, batches)) * repeats
    for name in order:
        ns = np.asarray(timings[name], dtype=np.float64)
        p50, p95 = np.percentile(ns, [50, 95]) / 1e6
        layouts[name].update(samples=len(ns), p50_ms=float(p50), p95_ms=float(p95),
                             ids_per_second=float(total_ids * 1e9 / ns.sum()) if ns.sum() else None,
                             p95_blocks=float(np.percentile(reads[name], 95)),
                             block_reads_per_pass=sum(reads[name]), byte_exact=True)
    deltas = np.asarray(paired_deltas, dtype=np.float64)
    rng = np.random.default_rng(0)
    if len(deltas):
        bootstrap = np.median(deltas[rng.integers(0, len(deltas), size=(2000, len(deltas)))], axis=1)
        delta_median = float(np.median(deltas))
        delta_ci = [float(np.percentile(bootstrap, 2.5)), float(np.percentile(bootstrap, 97.5))]
        wins = int(np.count_nonzero(deltas > 0))
    else:
        delta_median, delta_ci, wins = 0.0, [0.0, 0.0], 0
    lowest = min(layout["p95_ms"] for layout in layouts.values())
    winners = [name for name in order if layouts[name]["p95_ms"] == lowest]
    return {"source_sha256": source_hash, "trace_sha256": trace_hash, "dim": dim,
            "rows": len(table), "batches": len(batches), "repeats": repeats,
            "timing": "NativeRows.rows including Python overhead, one warmup pass, zero native cache",
            "predicted_layout": plan["recommended"], "layouts": layouts,
            "paired": {"samples": int(len(deltas)),
                       "raw_minus_dedup_median_ms": delta_median,
                       "raw_minus_dedup_median_ms_bootstrap95": delta_ci,
                       "dedup_faster_fraction": wins / len(deltas) if len(deltas) else 0.0,
                       "bootstrap_seed": 0},
            "lowest_observed_p95": winners[0] if len(winners) == 1 else "tie"}
