set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "${REMOTE_WORKDIR}/ngram-structure-20261031/query-source"
printf 'running\n' > "${REMOTE_WORKDIR}/ngram-structure-20261031/status-fp16"
trap 'printf "failed\n" > "${REMOTE_WORKDIR}/ngram-structure-20261031/status-fp16"' ERR
nice -n 19 ${REMOTE_WORKDIR}/miniconda3/envs/gemma4/bin/python -m tools.benchmark_large_structure run \
  --training-dir ${REMOTE_WORKDIR}/meft-cpu-capacity-20261030/training2 \
  --output-dir "${REMOTE_WORKDIR}/ngram-structure-20261031/results-fp16" \
  --native-library "${REMOTE_WORKDIR}/ngram-structure-20261031/source/build/libmeft_rows.so" \
  --structural-library "${REMOTE_WORKDIR}/ngram-structure-20261031/source/build/libmeft_structural.so" \
  --corpus-zip ${REMOTE_WORKDIR}/meft-cpu-capacity-20261030/enwik8.zip \
  --encodings "fp16" --thresholds .99,.98,.97,.95,.90 \
  --norm-ratio .99 --sample-per-order 4096 --trace-rows 8192 \
  --batch-rows 512 --rounds 2 --repeat 10 --bag-count 1024 --seed 42
printf 'completed\n' > "${REMOTE_WORKDIR}/ngram-structure-20261031/status-fp16"
