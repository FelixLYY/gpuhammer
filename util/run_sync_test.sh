#!/bin/bash
echo "BASH_VERSION=$BASH_VERSION"
set -eo pipefail
export HAMMER_ROOT=/mnt/c/Users/felix/Documents/2026-Fall/CSC2237/Project/gpuhammer
cd "$HAMMER_ROOT"
bash util/run_delay_4060.sh
