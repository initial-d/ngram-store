"""Summarize archived layout replays and pair repeats by held-out request."""

import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median


def quantile(values, fraction):
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def read_report(path):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        return json.load(source)


def paired(run):
    requests = len(run["rows_per_request"])
    rounds = run["rounds"]
    first, random = (run["arms"][name] for name in ("first-zlib", "random-zlib"))
    count_index = run["counters"].index("last_decompressions")
    first_us, random_us, delta_us, delta_blocks = [], [], [], []
    for request in range(requests):
        indices = range(request, rounds * requests, requests)
        first_us.append(median(first["samples_us"][index] for index in indices))
        random_us.append(median(random["samples_us"][index] for index in indices))
        work = {random["work"][i][count_index] - first["work"][i][count_index] for i in indices}
        if len(work) != 1:
            raise ValueError("Uncached work changed for an identical request")
        delta_blocks.append(work.pop())
        delta_us.append(median(random["samples_us"][i] - first["samples_us"][i] for i in indices))
    tail = sorted(range(requests), key=random_us.__getitem__, reverse=True)[:math.ceil(requests * .05)]
    result = {"requests": requests, "repeats": rounds,
              "slower_and_more_decodes": sum(t > 0 and b > 0 for t, b in zip(delta_us, delta_blocks)),
              "slower_requests": sum(t > 0 for t in delta_us),
              "slowest_random_requests": len(tail),
              "slowest_random_requests_with_more_decodes": sum(delta_blocks[i] > 0 for i in tail),
              "tail_median_extra_decodes": median(delta_blocks[i] for i in tail),
              "tail_median_paired_extra_ms": median(delta_us[i] for i in tail) / 1000}
    if requests >= 10:
        blocks_mean, time_mean = mean(delta_blocks), mean(delta_us)
        x = [blocks - blocks_mean for blocks in delta_blocks]
        y = [elapsed - time_mean for elapsed in delta_us]
        covariance_sum = math.fsum(a * b for a, b in zip(x, y))
        x_squared = math.fsum(a * a for a in x)
        y_squared = math.fsum(b * b for b in y)
        result["pearson_r"] = covariance_sum / math.sqrt(x_squared * y_squared)
        result["r_squared"] = result["pearson_r"] ** 2
        result["slope_us_per_extra_decode"] = covariance_sum / x_squared
    result["paired_requests"] = [
        {"request_index": i, "first_median_us": first_us[i], "random_median_us": random_us[i],
         "median_paired_delta_us": delta_us[i], "extra_decodes": delta_blocks[i],
         "in_random_tail": i in tail}
        for i in range(requests)
    ]
    return result


def summarize(report):
    summary = {"core": report["protocol"]["core"], "batches": {}}
    for batch, run in report["timings"].items():
        rows = {}
        expected = run["rounds"] * len(run["rows_per_request"])
        blocks = run["counters"].index("last_block_reads")
        decodes = run["counters"].index("last_decompressions")
        for name, arm in run["arms"].items():
            samples = arm["samples_us"]
            work = arm["work"]
            if not run["all_row_bytes_identical"] or len(samples) != expected or len(work) != expected:
                raise ValueError(f"Incomplete samples for {name}")
            p50, p95 = median(samples), quantile(samples, .95)
            if not math.isclose(p50, arm["p50_us"]) or not math.isclose(p95, arm["p95_us"]):
                raise ValueError(f"Archived quantiles don't match samples for {name}")
            rows[name] = {"p50_us": p50, "p95_us": p95,
                          "mean_blocks": mean(w[blocks] for w in work),
                          "mean_decodes": mean(w[decodes] for w in work)}
        summary["batches"][batch] = {"arms": rows, "paired_random_minus_first_zlib": paired(run)}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({str(path): summarize(read_report(path)) for path in args.reports},
                     indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
