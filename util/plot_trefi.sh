#!/bin/bash
export HAMMER_ROOT=/mnt/c/Users/felix/Documents/2026-Fall/CSC2237/Project/gpuhammer
export MPLBACKEND=Agg
cd "$HAMMER_ROOT"
python3 util/plot_delay.py 10000 "$1" 0 24
mv delay_plot_21agg_b0.png "delay_plot_trefi${1}.png" 2>/dev/null || true
echo "Saved: $HAMMER_ROOT/delay_plot_trefi${1}.png"
