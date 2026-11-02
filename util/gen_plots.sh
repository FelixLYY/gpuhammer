#!/bin/bash
source ~/miniconda3/etc/profile.d/conda.sh 2>/dev/null
conda activate rmm_dev 2>/dev/null
for t in 1950 3900 7800; do
  bash /mnt/c/Users/felix/Documents/2026-Fall/CSC2237/Project/gpuhammer/util/plot_trefi.sh "$t"
done
