#!/bin/bash
set -eu
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd ${REMOTE_WORKDIR}/meft-cpu-capacity-20261030/source-sparse
${REMOTE_WORKDIR}/meft-cuda-20261030/compat/bin/python -m tools.benchmark_sparse_blocks --training-dir ${REMOTE_WORKDIR}/meft-cpu-capacity-20261030/training2 --query-manifest ${REMOTE_WORKDIR}/meft-cpu-capacity-20261030/capacity/queries-ordinary.json --output-dir ${REMOTE_WORKDIR}/meft-cpu-capacity-20261030/sparse --native-library ${REMOTE_WORKDIR}/meft-cpu-capacity-20261030/source-sparse/build/libmeft_rows.so --block-rows 8 32 256 --reuse-baseline ${REMOTE_WORKDIR}/meft-cpu-capacity-20261030/capacity/native-ordinary.men --repeat 20
