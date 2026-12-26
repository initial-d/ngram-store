# Incidence-grouped training evidence

This directory contains the reproducibility materials for the paper's
incidence-grouped training audits. It is intentionally separate from model
checkpoints and datasets. The source scripts, compact result JSON files, and
raw training logs are versioned here.

## Contents

- `src/run_agnews_two_experiments.py` runs the controlled AG News pruning and
  incidence-grouped study.
- `src/dbpedia_grouped_train.py` prepares and trains the full DBpedia
  word-and-punctuation 1--4-gram audit. It includes the corrected CUDA peak
  measurement protocol. The peak counter is reset after model, optimizer and
  group-size initialization, and the final test pass uses the in-memory model
  without reloading a GPU checkpoint.
- `results/agnews_full/` contains the full-scale AG News LR=10 exact and
  grouped result JSON files.
- `results/dbpedia/` contains the remeasured DBpedia exact and grouped result
  JSON files used in the paper.
- `logs/` contains the original audit logs and the corrected remeasurement
  logs. The `*_remeasure.log` files are the values reported in the current
  paper.

## DBpedia reproduction

The script expects a directory containing `train.parquet` and `test.parquet`
with `title`, `content` and `label` columns. It writes prepared arrays and
result JSON to the output directory.

```bash
python src/dbpedia_grouped_train.py prepare --root /path/to/data --out prepared
python src/dbpedia_grouped_train.py groups --root /path/to/data --out prepared
python src/dbpedia_grouped_train.py train --root /path/to/data --out prepared --variant exact
python src/dbpedia_grouped_train.py train --root /path/to/data --out prepared --variant grouped
```

The reported audit used Python from the `gemma4` environment, PyTorch sparse
SGD, a 128-dimensional mean `EmbeddingBag`, batch size 512, ten epochs, zero
initialization, seed 3, LR=10 with linear decay, and one A800 GPU. The data
and `.pt` checkpoints are omitted from this repository because they are large
and are not required to inspect the protocol or the reported measurements.

## AG News reproduction

The AG News driver expects the standard `train.csv` and `test.csv` files and
supports the controlled pruning and grouped modes described in its `--help`
output. The full-scale AG News JSON files are retained here as compact audit
artifacts. Large intermediate arrays and checkpoints are omitted.

## Paper mapping

The files support the full-scale AG News and DBpedia grouped-training results
reported in the paper's incidence-grouped training section and tables. They
also preserve the corrected memory-measurement implementation that excludes a
transient GPU checkpoint reload.
