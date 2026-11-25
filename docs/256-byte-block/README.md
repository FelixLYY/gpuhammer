# 256-byte block tests

These are the three independent 6 GiB-allocation, 1 GiB-scan runs documented
in the repository README. Each used a 128-byte scan step and
`BLOCK_GRANULARITY=1`, testing all 256 byte offsets in each of 1,000 sampled
stable 256-byte blocks against the discovered bank reference and block start.

| Run | Blocks fully consistent | Offset checks consistent |
|---|---:|---:|
| [run1](./run1/) | 1,000 / 1,000 | 256,000 / 256,000 |
| [run2](./run2/) | 1,000 / 1,000 | 256,000 / 256,000 |
| [run3](./run3/) | 1,000 / 1,000 | 256,000 / 256,000 |

Each run directory contains `banks.txt`, both conflict scans, the inferred row
groups, the uncertainty output, and `block_bytes_0.txt` with per-block checks.
The [run logs](.) report `granularity=1` and the aggregate consistency counts.

These are timing-based classifications, not physical-address decoding.
