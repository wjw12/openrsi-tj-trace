#!/bin/sh
set -eu
# Starting directory must contain the supplied Python scripts.
# Always write to a fresh directory.
base=$(pwd)
work=$(mktemp -d "$base/recomputed.XXXXXXXX")
printf 'Writing fresh results under %s\n' "$work"
cd "$work"
mkdir data
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -u "$base/independent.py"
python -u "$base/certified.py" data/validated.jsonl
python -u "$base/fine.py" data/fine.jsonl
python -u "$base/enclosure.py"
python -u "$base/crossing.py"
python -u "$base/geometry.py"
