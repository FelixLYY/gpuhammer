#pragma once

// Same-bank multi-warp RFM probe, run inside same_allocation_map's live allocation.
//
// For one bank's row set, one row is the PRIMARY. A single observer thread times
// repeated loads of the primary address (the RFM_leakage latency trace) while N
// other threads, each in its own warp (lane 0 only), repeatedly load one distinct
// row of the same bank. If the combined activations make the bank run an RFM, the
// primary's latency shows large spikes. Once the full set triggers, rows are
// removed one chunk at a time to find a minimal set that still triggers.
//
// Everything is configured with RFM_SET_* environment variables because the
// positional arguments of same_allocation_map are already overloaded; see
// config_from_environment().

#include "rfm_set_reduce.hpp"

#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <optional>
#include <random>
#include <sstream>
#include <thread>

namespace rfm_set {

using Groups = std::vector<std::vector<uint64_t>>;

constexpr unsigned warp_size = 32;
constexpr unsigned max_warps_per_block = 32;
constexpr uint64_t barrier_timeout_cycles = 2000000000ull;
constexpr uint64_t max_idle_cycles = 10000000ull;

struct Control {
  unsigned arrived;
  unsigned done;
  unsigned barrier_timeout;
  unsigned checksum;
  unsigned long long secondary_loads;
  unsigned long long secondary_cycles;  // summed over lanes: cycles each lane spent looping
};

__device__ unsigned smid() {
  unsigned result;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(result));
  return result;
}

// Spin barrier across every participating thread. All blocks are co-resident
// (checked on the host), and a timeout stops a missed rendezvous from hanging.
__device__ void rendezvous(Control *control, unsigned participants) {
  atomicAdd(&control->arrived, 1u);
  unsigned long long begin = clock64();
  while (atomicAdd(&control->arrived, 0u) < participants) {
    if ((unsigned long long)clock64() - begin > barrier_timeout_cycles) {
      atomicExch(&control->barrier_timeout, 1u);
      return;
    }
  }
}

// Block 0 / thread 0 observes the primary. Every other block holds up to 32 warps;
// lane 0 of each warp loads one secondary row until the observer finishes.
// Idle = true is the same kernel with one change: lane 0 spins for idle_cycles SM
// cycles after every secondary load (nothing is added when idle_cycles is 0, so that
// case is identical to Idle = false). The observer is still checked every 32 loads,
// so a lane may run up to 32 idle periods past the observer's end; that tail only
// lengthens the kernel. Idle = false ignores idle_cycles.
template <bool Idle>
__global__ void rfm_set_trace(volatile uint32_t *primary, uint8_t *layout,
                              const uint64_t *offsets, unsigned n,
                              unsigned samples, uint64_t max_loads,
                              Control *control, uint32_t *latencies,
                              uint32_t *sm_ids, unsigned long long *timing,
                              unsigned long long idle_cycles) {
  if (threadIdx.x == 0) sm_ids[blockIdx.x] = smid();
  if (blockIdx.x == 0) {
    if (threadIdx.x != 0) return;
    rendezvous(control, n + 1);
    uint32_t sum = 0, start, end;
    unsigned long long clock_begin = clock64(), timer_begin;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(timer_begin));
    #pragma unroll 1
    for (unsigned i = 0; i < samples; ++i) {
      // The load-dependent predicate forces the end clock read to wait for the load.
      asm volatile(
          "{\n\t"
          ".reg .u32 value;\n\t"
          ".reg .pred ready;\n\t"
          "mov.u32 %0, %%clock;\n\t"
          "ld.volatile.global.u32 value, [%3];\n\t"
          "add.u32 %2, %2, value;\n\t"
          "setp.eq.u32 ready, %2, 0;\n\t"
          "@ready mov.u32 %1, %%clock;\n\t"
          "@!ready mov.u32 %1, %%clock;\n\t"
          "}"
          : "=&r"(start), "=&r"(end), "+r"(sum) : "l"(primary) : "memory");
      latencies[i] = end - start;
      asm volatile("discard.global.L2 [%0], 128;" : "+l"(primary));
    }
    atomicXor(&control->checksum, sum);
    unsigned long long clock_end = clock64(), timer_end;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(timer_end));
    timing[0] = clock_end - clock_begin;  // SM cycles over the whole sample loop
    timing[1] = timer_end - timer_begin;  // nanoseconds over the same loop
    __threadfence();
    atomicExch(&control->done, 1u);
    return;
  }
  if (threadIdx.x % warp_size) return;
  unsigned s = (blockIdx.x - 1) * (blockDim.x / warp_size) + threadIdx.x / warp_size;
  if (s >= n) return;
  volatile uint32_t *address = reinterpret_cast<volatile uint32_t *>(layout + offsets[s]);
  rendezvous(control, n + 1);
  uint32_t temp = 0;
  uint64_t k = 0;
  unsigned long long lane_begin = clock64();
  #pragma unroll 1
  for (; k < max_loads; ++k) {
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(temp) : "l"(address));
    asm volatile("discard.global.L2 [%0], 128;" : "+l"(address));
    if constexpr (Idle) {
      if (idle_cycles) {
        unsigned long long begin = clock64();
        while ((unsigned long long)clock64() - begin < idle_cycles) {
        }
      }
    }
    if ((k & 31) == 31 && *reinterpret_cast<volatile unsigned *>(&control->done)) {
      ++k;
      break;
    }
  }
  atomicXor(&control->checksum, temp);
  atomicAdd(&control->secondary_loads, (unsigned long long)k);
  atomicAdd(&control->secondary_cycles, (unsigned long long)clock64() - lane_begin);
}

struct Result {
  std::vector<uint32_t> latency;
  uint64_t secondary_loads = 0;
  uint64_t secondary_cycles = 0;  // sum over lanes; / secondary_loads = cycles per load
  uint64_t observer_cycles = 0;  // SM cycles over the observer's sample loop
  double sm_mhz = 0;  // effective SM clock over the sample loop (cycles / ns)
  unsigned observer_sm = 0;
  unsigned secondary_blocks = 0;
  unsigned secondary_blocks_on_observer_sm = 0;
  bool barrier_ok = true;
};

class Probe {
  uint8_t *layout_;
  unsigned samples_, max_n_;
  uint64_t max_loads_;
  int sm_count_ = 0;
  uint32_t *d_latency_ = nullptr, *d_sm_ = nullptr;
  uint64_t *d_offsets_ = nullptr;
  unsigned long long *d_timing_ = nullptr;
  Control *d_control_ = nullptr;
  size_t sm_slots_;

 public:
  Probe(uint8_t *layout, unsigned samples, unsigned max_n, uint64_t max_loads)
      : layout_(layout), samples_(samples), max_n_(max_n), max_loads_(max_loads),
        sm_slots_(2 + (max_n + max_warps_per_block - 1) / max_warps_per_block) {
    gpuErrchk(cudaDeviceGetAttribute(&sm_count_, cudaDevAttrMultiProcessorCount, 0));
    gpuErrchk(cudaMalloc(&d_latency_, samples * sizeof(uint32_t)));
    gpuErrchk(cudaMalloc(&d_sm_, sm_slots_ * sizeof(uint32_t)));
    gpuErrchk(cudaMalloc(&d_offsets_, std::max(max_n, 1u) * sizeof(uint64_t)));
    gpuErrchk(cudaMalloc(&d_control_, sizeof(Control)));
    gpuErrchk(cudaMalloc(&d_timing_, 2 * sizeof(unsigned long long)));
  }
  Probe(const Probe &) = delete;
  Probe &operator=(const Probe &) = delete;
  ~Probe() {
    cudaFree(d_timing_);
    cudaFree(d_control_);
    cudaFree(d_offsets_);
    cudaFree(d_sm_);
    cudaFree(d_latency_);
  }

  Result run(uint64_t primary_offset, const std::vector<uint64_t> &offsets,
             std::optional<uint64_t> idle_cycles = std::nullopt) {
    unsigned n = offsets.size();
    if (n > max_n_) throw std::invalid_argument("more secondaries than allocated");
    unsigned warps = n ? std::min(n, max_warps_per_block) : 1;
    unsigned secondary_blocks = n ? (n + warps - 1) / warps : 0;
    unsigned grid = 1 + secondary_blocks, block = warp_size * warps;
    int per_sm = 0;
    if (idle_cycles) {
      gpuErrchk(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &per_sm, rfm_set_trace<true>, block, 0));
    } else {
      gpuErrchk(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
          &per_sm, rfm_set_trace<false>, block, 0));
    }
    if ((uint64_t)per_sm * sm_count_ < grid)
      throw std::runtime_error("rfm_set: blocks cannot all be resident at once");
    if (n)
      gpuErrchk(cudaMemcpy(d_offsets_, offsets.data(), n * sizeof(uint64_t),
                           cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemset(d_control_, 0, sizeof(Control)));
    gpuErrchk(cudaMemset(d_sm_, 0xff, sm_slots_ * sizeof(uint32_t)));
    gpuErrchk(cudaMemset(d_timing_, 0, 2 * sizeof(unsigned long long)));
    auto *primary = reinterpret_cast<volatile uint32_t *>(layout_ + primary_offset);
    if (idle_cycles)
      rfm_set_trace<true><<<grid, block>>>(
          primary, layout_, d_offsets_, n, samples_, max_loads_, d_control_, d_latency_,
          d_sm_, d_timing_, *idle_cycles);
    else
      rfm_set_trace<false><<<grid, block>>>(
          primary, layout_, d_offsets_, n, samples_, max_loads_, d_control_, d_latency_,
          d_sm_, d_timing_, 0);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());
    Result result;
    unsigned long long timing[2];
    gpuErrchk(cudaMemcpy(timing, d_timing_, sizeof(timing), cudaMemcpyDeviceToHost));
    result.observer_cycles = timing[0];
    result.sm_mhz = timing[1] ? 1000.0 * timing[0] / timing[1] : 0.0;
    result.latency.resize(samples_);
    gpuErrchk(cudaMemcpy(result.latency.data(), d_latency_, samples_ * sizeof(uint32_t),
                         cudaMemcpyDeviceToHost));
    Control control;
    gpuErrchk(cudaMemcpy(&control, d_control_, sizeof(Control), cudaMemcpyDeviceToHost));
    std::vector<uint32_t> sm(sm_slots_);
    gpuErrchk(cudaMemcpy(sm.data(), d_sm_, sm_slots_ * sizeof(uint32_t),
                         cudaMemcpyDeviceToHost));
    result.secondary_loads = control.secondary_loads;
    result.secondary_cycles = control.secondary_cycles;
    result.barrier_ok = control.barrier_timeout == 0;
    result.observer_sm = sm[0];
    result.secondary_blocks = secondary_blocks;
    for (unsigned b = 1; b <= secondary_blocks; ++b)
      result.secondary_blocks_on_observer_sm += sm[b] == sm[0];
    return result;
  }
};

// Config for the optional sub-bank clustering stage (see cluster_subbanks() below);
// embedded in Config so RFM_SET_SUBBANK_* can be parsed alongside the rest.
struct SubbankConfig {
  unsigned count = 0;              // expected sub-banks per bank; 0 = clustering disabled
  uint64_t reps = 24;              // representative rows sampled for clustering
  uint64_t stage1_acts = 4000000;  // max activations per representative-pair test
  uint64_t warmup_acts = 4000;     // accesses ignored before spike detection
  uint64_t mad_k = 6;              // spike threshold = median + mad_k * MAD (calibration)
  uint64_t confirm_acts = 64;      // accesses to continue after the first spike
  uint64_t pairs = 0;              // 0 = all representative pairs; N>0 = sample N random pairs
  bool enabled() const { return count > 0; }
};

// Config for the optional reduced-set hammer+bit-flip verification (see
// verify_hammer_bank() below); embedded in Config so RFM_SET_HAMMER_* can be parsed
// alongside the rest.
struct HammerConfig {
  bool enabled = false;          // RFM_SET_HAMMER_VERIFY
  uint64_t iterations = 46000;   // RFM_SET_HAMMER_ITERATIONS (util/run_campaign.py's count)
  unsigned repeats = 1;          // RFM_SET_HAMMER_REPEATS
  // Extra neighbor rows at +-2, +-4, ... (index positions in bank.groups) checked for
  // flips alongside the primary row; 0 = primary row only. This reuses the same
  // index-adjacency heuristic as hammer_bank()'s own get_sequential_victims, which is
  // NOT verified physical DRAM-row adjacency.
  unsigned victim_radius = 1;    // RFM_SET_HAMMER_VICTIM_RADIUS
  bool stop_on_flip = false;     // RFM_SET_HAMMER_STOP_ON_FLIP
  // Refresh-sync delay values (busy-wait additions between hammer rounds) to try, each
  // for `repeats` shots; default {0} = no delay (unchanged behavior). See "Step 2:
  // Observe Correct Delay for Alignment" for how a delay value is normally derived; this
  // sweeps a list instead of requiring a separate calibration pass first.
  std::vector<uint64_t> delay_list = {0};  // RFM_SET_HAMMER_DELAY_LIST
  uint64_t period = 1;                     // RFM_SET_HAMMER_PERIOD
};

// Config for the optional extended same-RFM-group row discovery (see the extension
// block in run_bank() below); embedded in Config so RFM_SET_EXTEND_* can be parsed
// alongside the rest.
struct ExtendConfig {
  bool enabled = false;   // RFM_SET_EXTEND
  // Repeats per candidate row tested; 0 = reuse the main repeats (RFM_SET_REPEATS).
  // Every remaining eligible row is tested once reduction confirms, so lowering this
  // bounds the (potentially large: one test per remaining row in the bank) extra cost.
  unsigned repeats = 0;   // RFM_SET_EXTEND_REPEATS
};

struct Stats {
  unsigned spikes = 0;
  uint32_t median = 0, p99 = 0, max = 0;
};

inline Stats stats(const std::vector<uint32_t> &values, uint32_t threshold) {
  Stats result;
  if (values.empty()) return result;
  std::vector<uint32_t> sorted(values);
  std::sort(sorted.begin(), sorted.end());
  result.median = sorted[sorted.size() / 2];
  result.p99 = sorted[(size_t)(0.99 * (sorted.size() - 1))];
  result.max = sorted.back();
  for (uint32_t value : values) result.spikes += value > threshold;
  return result;
}

struct Config {
  bool enabled = false;
  unsigned max_n = 0;
  std::vector<unsigned> n_list;  // empty = 1,2,4,... up to max_n
  unsigned samples = 1000;
  unsigned repeats = 5;
  uint64_t max_loads = 5000000;
  uint64_t threshold = 0;  // 0 = max(1500, 3 * baseline median)
  unsigned min_spikes = 10;
  unsigned shift_percent = 300;  // median >= this % of the baseline median also triggers; 0 = off
  // The reduction stage (reduction tests, confirmation, per-member retests, idle sweep) uses
  // this median rule. It follows shift_percent unless RFM_SET_REDUCE_SHIFT_PERCENT overrides it.
  unsigned reduce_shift_percent = 300;
  bool reduce = true;
  bool control = true;
  uint64_t seed = 42;
  long primary_row = -1;  // index into the eligible rows; -1 = middle
  unsigned pause_ms = 0;
  // Idle sweep of the reduced set: idle SM cycles added after every secondary load.
  uint64_t idle_max = 0;                // 0 = off unless idle_list is given
  uint64_t idle_start = 64;             // first nonzero value of the default doubling list
  std::vector<uint64_t> idle_list;      // explicit values (0 is always added)
  unsigned idle_refine = 4;             // bisection tests between the last trigger and first clear
  bool idle_enabled() const { return idle_max || !idle_list.empty(); }
  // A row holds exactly 8 offsets at step 256; larger groups are merged rows from a
  // noisy mapping, smaller ones are incomplete (same rule as concurrent_row_pairs.cuh).
  size_t row_size = 8;
  // Splits a bank's eligible rows into up to subbank.count sub-banks (see
  // cluster_subbanks()) before running the N sweep/reduce/idle sweep once per cluster
  // instead of once over the whole bank. Disabled (subbank.count == 0) by default.
  SubbankConfig subbank;
  // Optional hammer+bit-flip verification of the reduced set once it confirms (see
  // verify_hammer_bank()). Disabled (hammer.enabled == false) by default.
  HammerConfig hammer;
  // Optional extended same-RFM-group row discovery, testing every other eligible row in
  // the bank against the confirmed reduced set (see the extension block in run_bank()).
  // When enabled and a hammer verification also runs, the hammer step attacks the
  // expanded row set instead of just the reduced set. Disabled by default.
  ExtendConfig extend;
};

inline uint64_t env_number(const char *name, uint64_t fallback, uint64_t low,
                           uint64_t high) {
  const char *text = std::getenv(name);
  if (!text || !*text) return fallback;
  std::string input(text);
  uint64_t value = 0;
  auto parsed = std::from_chars(input.data(), input.data() + input.size(), value);
  if (parsed.ec != std::errc() || parsed.ptr != input.data() + input.size() ||
      value < low || value > high)
    throw std::invalid_argument(std::string(name) + " must be an integer in " +
                                std::to_string(low) + ".." + std::to_string(high) +
                                ", got '" + input + "'");
  return value;
}

// RFM_SET_MAX_N          secondary rows/warps in the full set; enables the mode (1..1024)
// RFM_SET_N_LIST         comma list of N to sweep (default 1,2,4,.. and MAX_N)
// RFM_SET_SAMPLES        primary latency samples per trial (default 1000)
// RFM_SET_REPEATS        trials per (series, N) and per reduction test (default 5)
// RFM_SET_THRESHOLD      spike latency in cycles; 0/unset = max(1500, 3 x baseline median)
// RFM_SET_MIN_SPIKES     samples above the threshold for a trial to count as RFM (default 10)
// RFM_SET_SHIFT_PERCENT  a trial also counts if its median latency reaches this % of the
//                        baseline median, which catches whole-trace level shifts that never
//                        cross the spike threshold (default 300 = 3x; 0 disables)
// RFM_SET_REDUCE_SHIFT_PERCENT  optional override of that median rule for the reduction
//                        stage only (reduction tests, confirmation, per-member retests and
//                        the idle sweep); default = RFM_SET_SHIFT_PERCENT, so one rule is
//                        used everywhere
// RFM_SET_REDUCE         1 = reduce a triggering full set to a minimal one (default 1)
// RFM_SET_CONTROL        1 = also run N rows of a different bank as a control (default 1)
// RFM_SET_SEED           shuffle seed for row choice and trial order (default 42)
// RFM_SET_PRIMARY_ROW    index among the eligible rows used as primary (default: middle)
// RFM_SET_MAX_LOADS      per-secondary load cap if the observer never finishes
// RFM_SET_PAUSE_MS       idle gap after every trial (default 0)
//
// Idle sweep (runs after a successful reduction; the reduced set is re-run with
// lane 0 of every secondary warp spinning for a given number of SM cycles after
// each load, to find how much idle time stops the trigger):
// RFM_SET_IDLE_MAX       largest idle cycles per load (0 = off unless IDLE_LIST is set)
// RFM_SET_IDLE_START     first nonzero value of the default doubling list (default 64)
// RFM_SET_IDLE_LIST      comma list of idle cycle values instead of the doubling list
// RFM_SET_IDLE_REFINE    bisection tests between the last triggering and first
//                        non-triggering value (default 4; 0 = coarse sweep only)
//
// Sub-bank clustering (runs before the N sweep; see cluster_subbanks()). A bank's row
// groups only resolve to bank granularity, so this splits them into candidate physical
// sub-banks via pairwise RFM-trigger timing (ported from subbank_probe_main.cu, run in
// this SAME live allocation), then the usual N sweep/reduce/idle sweep runs once per
// cluster instead of once over the whole bank:
// RFM_SET_SUBBANK_N            expected sub-banks per bank; 0 = clustering disabled
//                               (default), i.e. unchanged single-bank behavior
// RFM_SET_SUBBANK_REPS         representative rows sampled for clustering (default 24)
// RFM_SET_SUBBANK_STAGE1_ACTS  max activations per representative-pair test (default 4000000)
// RFM_SET_SUBBANK_WARMUP       accesses ignored before spike detection (default 4000)
// RFM_SET_SUBBANK_MAD_K        spike threshold = median + MAD_K * MAD of calibration (default 6)
// RFM_SET_SUBBANK_CONFIRM      accesses to continue after the first spike (default 64)
// RFM_SET_SUBBANK_PAIRS        0 = all representative pairs (default); N>0 = sample N
//                               random pairs (reduces clustering time at O(reps^2) pairs)
//
// Hammer+bit-flip verification of the reduced set (runs after a successful reduction;
// see verify_hammer_bank()). Uses the reduced set as the AGGRESSOR rows and the primary
// row (plus optional index-adjacent neighbors) as the VICTIM row(s), hammered with one
// warp per aggressor row (same concurrency shape as the N sweep/reduction), then checked
// with the project's existing bit-flip verifier (verify_all_content):
// RFM_SET_HAMMER_VERIFY         1 = run it (default 0 = off; unchanged behavior otherwise)
// RFM_SET_HAMMER_ITERATIONS     hammer iterations (default 46000, util/run_campaign.py's count)
// RFM_SET_HAMMER_REPEATS        times to repeat the whole write+hammer+verify shot (default 1)
// RFM_SET_HAMMER_VICTIM_RADIUS  extra neighbor rows at index +-2, +-4, ... checked
//                               alongside the primary row (default 1; 0 = primary row only;
//                               NOT verified physical DRAM-row adjacency, same heuristic as
//                               hammer_bank()'s own get_sequential_victims)
// RFM_SET_HAMMER_STOP_ON_FLIP   1 = stop repeating once a flip is found (default 0)
// RFM_SET_HAMMER_DELAY_LIST     comma list of refresh-sync delay values to try, each for
//                               RFM_SET_HAMMER_REPEATS shots (default "0" = no delay; 0
//                               is always included); see "Step 2: Observe Correct Delay
//                               for Alignment" for how to derive a value on this GPU
// RFM_SET_HAMMER_PERIOD         hammer rounds between delay insertions (default 1)
//
// Extended same-RFM-group row discovery (runs after a successful reduction, before the
// hammer step if both are enabled). The reduced set only came from a sample of up to
// RFM_SET_MAX_N rows; this tests every OTHER eligible row in the bank by swapping it in
// for the reduced set's single most essential member (the one whose removal alone most
// reduced triggering in the per-member retest) and checking whether the resulting
// same-size set still triggers. Rows that do are classified as sharing the primary's
// RFM/sub-bank group. If a hammer verification also runs, it attacks this expanded set
// instead of just the reduced set:
// RFM_SET_EXTEND         1 = run it (default 0 = off; unchanged behavior otherwise)
// RFM_SET_EXTEND_REPEATS repeats per candidate row; 0 = reuse RFM_SET_REPEATS (default 0).
//                        This can be expensive: one test per remaining eligible row in
//                        the bank, which can be 100+ rows.
inline Config config_from_environment() {
  Config config;
  config.max_n = env_number("RFM_SET_MAX_N", 0, 0, 1024);
  if (!config.max_n) return config;
  config.enabled = true;
  config.samples = env_number("RFM_SET_SAMPLES", 1000, 10, 1000000);
  config.repeats = env_number("RFM_SET_REPEATS", 5, 1, 100);
  config.max_loads = env_number("RFM_SET_MAX_LOADS", 5000000, 32, 1ull << 40);
  config.threshold = env_number("RFM_SET_THRESHOLD", 0, 0, 100000000);
  config.min_spikes = env_number("RFM_SET_MIN_SPIKES", 10, 1, 1000000);
  config.shift_percent = env_number("RFM_SET_SHIFT_PERCENT", 300, 0, 100000);
  config.reduce_shift_percent = env_number("RFM_SET_REDUCE_SHIFT_PERCENT",
                                           config.shift_percent, 0, 100000);
  config.reduce = env_number("RFM_SET_REDUCE", 1, 0, 1);
  config.control = env_number("RFM_SET_CONTROL", 1, 0, 1);
  config.seed = env_number("RFM_SET_SEED", 42, 0, ~0ull);
  config.pause_ms = env_number("RFM_SET_PAUSE_MS", 0, 0, 600000);
  config.idle_max = env_number("RFM_SET_IDLE_MAX", 0, 0, max_idle_cycles);
  config.idle_start = env_number("RFM_SET_IDLE_START", 64, 1, max_idle_cycles);
  config.idle_refine = env_number("RFM_SET_IDLE_REFINE", 4, 0, 32);
  if (const char *list = std::getenv("RFM_SET_IDLE_LIST"); list && *list) {
    std::stringstream stream(list);
    std::string item;
    while (std::getline(stream, item, ',')) {
      uint64_t value = 0;
      auto parsed = std::from_chars(item.data(), item.data() + item.size(), value);
      if (item.empty() || parsed.ec != std::errc() ||
          parsed.ptr != item.data() + item.size() || value > max_idle_cycles)
        throw std::invalid_argument("RFM_SET_IDLE_LIST entries must be 0.." +
                                    std::to_string(max_idle_cycles));
      config.idle_list.push_back(value);
    }
    config.idle_list.push_back(0);
    std::sort(config.idle_list.begin(), config.idle_list.end());
    config.idle_list.erase(std::unique(config.idle_list.begin(), config.idle_list.end()),
                           config.idle_list.end());
  }
  uint64_t primary = env_number("RFM_SET_PRIMARY_ROW", ~0ull, 0, ~0ull);
  if (primary != ~0ull) config.primary_row = (long)primary;
  if (config.min_spikes > config.samples)
    throw std::invalid_argument("RFM_SET_MIN_SPIKES exceeds RFM_SET_SAMPLES");
  config.subbank.count = env_number("RFM_SET_SUBBANK_N", 0, 0, 32);
  if (config.subbank.enabled()) {
    config.subbank.reps = env_number("RFM_SET_SUBBANK_REPS", 24, 2, 1024);
    config.subbank.stage1_acts =
        env_number("RFM_SET_SUBBANK_STAGE1_ACTS", 4000000, 1000, 1ull << 40);
    config.subbank.warmup_acts = env_number("RFM_SET_SUBBANK_WARMUP", 4000, 0, 1ull << 40);
    config.subbank.mad_k = env_number("RFM_SET_SUBBANK_MAD_K", 6, 1, 1000);
    config.subbank.confirm_acts = env_number("RFM_SET_SUBBANK_CONFIRM", 64, 0, 1ull << 30);
    config.subbank.pairs = env_number("RFM_SET_SUBBANK_PAIRS", 0, 0, ~0ull);
    if (config.subbank.warmup_acts >= config.subbank.stage1_acts)
      throw std::invalid_argument("RFM_SET_SUBBANK_WARMUP must be less than "
                                  "RFM_SET_SUBBANK_STAGE1_ACTS");
  }
  config.hammer.enabled = env_number("RFM_SET_HAMMER_VERIFY", 0, 0, 1);
  if (config.hammer.enabled) {
    config.hammer.iterations = env_number("RFM_SET_HAMMER_ITERATIONS", 46000, 1, 1ull << 40);
    config.hammer.repeats = env_number("RFM_SET_HAMMER_REPEATS", 1, 1, 1000);
    config.hammer.victim_radius = env_number("RFM_SET_HAMMER_VICTIM_RADIUS", 1, 0, 1000);
    config.hammer.stop_on_flip = env_number("RFM_SET_HAMMER_STOP_ON_FLIP", 0, 0, 1);
    config.hammer.period = env_number("RFM_SET_HAMMER_PERIOD", 1, 1, 1ull << 32);
    if (const char *list = std::getenv("RFM_SET_HAMMER_DELAY_LIST"); list && *list) {
      config.hammer.delay_list.clear();
      std::stringstream stream(list);
      std::string item;
      while (std::getline(stream, item, ',')) {
        uint64_t value = 0;
        auto parsed = std::from_chars(item.data(), item.data() + item.size(), value);
        if (item.empty() || parsed.ec != std::errc() ||
            parsed.ptr != item.data() + item.size())
          throw std::invalid_argument("RFM_SET_HAMMER_DELAY_LIST entries must be "
                                      "non-negative integers");
        config.hammer.delay_list.push_back(value);
      }
      config.hammer.delay_list.push_back(0);
      std::sort(config.hammer.delay_list.begin(), config.hammer.delay_list.end());
      config.hammer.delay_list.erase(
          std::unique(config.hammer.delay_list.begin(), config.hammer.delay_list.end()),
          config.hammer.delay_list.end());
    }
  }
  config.extend.enabled = env_number("RFM_SET_EXTEND", 0, 0, 1);
  if (config.extend.enabled)
    config.extend.repeats = env_number("RFM_SET_EXTEND_REPEATS", 0, 0, 1000);
  if (const char *list = std::getenv("RFM_SET_N_LIST"); list && *list) {
    std::stringstream stream(list);
    std::string item;
    while (std::getline(stream, item, ',')) {
      unsigned value = 0;
      auto parsed = std::from_chars(item.data(), item.data() + item.size(), value);
      if (item.empty() || parsed.ec != std::errc() ||
          parsed.ptr != item.data() + item.size() || value < 1 || value > config.max_n)
        throw std::invalid_argument("RFM_SET_N_LIST entries must be 1..RFM_SET_MAX_N");
      config.n_list.push_back(value);
    }
  }
  return config;
}

struct BankRows {
  std::string prefix;
  Groups groups;
};

inline std::vector<size_t> eligible_rows(const Groups &groups, size_t row_size) {
  std::vector<size_t> rows;
  for (size_t i = 0; i < groups.size(); ++i)
    if (groups[i].size() == row_size) rows.push_back(i);
  return rows;
}

template <typename T>
inline std::string join(const std::vector<T> &values, char separator = ';') {
  std::ostringstream out;
  for (size_t i = 0; i < values.size(); ++i) out << (i ? std::string(1, separator) : "") << values[i];
  return out.str();
}

struct Trial {
  std::string series;  // baseline, same_bank, other_bank, reduced, reduced_idle
  unsigned n, repeat;
  Result result;
  std::string run_directory;
  int64_t idle_cycles = -1;  // idle cycles after each secondary load; -1 = not an idle trial
  const char *phase = "";    // idle sweep only: coarse or refine
};

inline std::string run_name(const std::string &series, unsigned n, unsigned repeat) {
  char buffer[96];
  std::snprintf(buffer, sizeof(buffer), "%s_n%04u_rep%02u", series.c_str(), n, repeat);
  return buffer;
}

inline std::string idle_run_name(const std::string &series, uint64_t idle, unsigned repeat) {
  char buffer[96];
  std::snprintf(buffer, sizeof(buffer), "%s_idle%08llu_rep%02u", series.c_str(),
                (unsigned long long)idle, repeat);
  return buffer;
}

// Writes RFM_Leakage_data.txt and stdout.txt in the layout plot_rfm.py expects.
inline void save_run(const fs::path &runs, const Trial &trial, const void *primary) {
  fs::path directory = runs / trial.run_directory;
  fs::create_directories(directory);
  auto data = open_output(directory / "RFM_Leakage_data.txt");
  for (uint32_t value : trial.result.latency) data << value << '\n';
  auto log = open_output(directory / "stdout.txt");
  log << "primary_virtual_address=" << primary << "\nseries=" << trial.series
      << "\nsecondary_warps=" << trial.n << "\nrepeat=" << trial.repeat
      << "\nprimary_loads=" << trial.result.latency.size()
      << "\nsecondary_loads_total=" << trial.result.secondary_loads << '\n';
  if (trial.idle_cycles >= 0) log << "idle_cycles=" << trial.idle_cycles << '\n';
}

inline bool trigger_rule(const Result &result, const Config &config, uint32_t threshold,
                         uint32_t baseline_median, unsigned shift_percent) {
  if (!result.barrier_ok) return false;
  Stats s = stats(result.latency, threshold);
  bool spiky = s.spikes >= config.min_spikes;
  bool shifted = shift_percent &&
                 (uint64_t)s.median * 100 >= (uint64_t)baseline_median * shift_percent;
  return spiky || shifted;
}

// Re-runs the reduced set with `idle` SM cycles added after every secondary load
// (the same kernel as the main sweep plus a spin), to find how much idle time per
// load stops the trigger. A coarse sweep over the idle values (with an unloaded
// baseline interleaved in every repeat) finds the first idle value that no longer
// triggers; bisection then narrows the bracket. Uses the main sweep's baseline
// median and threshold so the results are directly comparable.
template <typename Launch>
inline void run_idle_sweep(const BankRows &bank, const std::vector<uint64_t> &offsets,
                           size_t reduced_n, const void *primary_address,
                           const fs::path &directory, const Config &config,
                           std::mt19937_64 &rng, uint32_t threshold,
                           uint32_t baseline_median, Launch &&launch) {
  auto triggered = [&](const Result &result) {
    return trigger_rule(result, config, threshold, baseline_median,
                        config.reduce_shift_percent);
  };
  auto majority = [](unsigned votes, unsigned repeats) { return votes * 2 > repeats; };
  std::vector<uint64_t> values =
      config.idle_list.empty() ? idle_sweep_values(config.idle_start, config.idle_max)
                               : config.idle_list;
  std::cout << "rfm_set reference=" << bank.prefix << " idle sweep: reduced set of "
            << reduced_n << " rows, idle cycles per load " << join(values, ',') << std::endl;

  std::vector<Trial> trials;
  auto run_one = [&](int64_t idle, unsigned repeat, const char *phase) {
    bool unloaded = idle < 0;
    Trial trial{unloaded ? "baseline" : "reduced_idle",
                unloaded ? 0u : (unsigned)reduced_n,
                repeat,
                {},
                unloaded ? idle_run_name("idle_baseline", 0, repeat)
                         : idle_run_name("reduced", idle, repeat),
                idle,
                phase};
    trial.result = unloaded ? launch(std::vector<uint64_t>{})
                            : launch(offsets, std::optional<uint64_t>((uint64_t)idle));
    save_run(directory / "runs", trial, primary_address);
    std::cout << "rfm_set reference=" << bank.prefix << " " << trial.run_directory
              << " loads=" << trial.result.secondary_loads
              << (trial.result.barrier_ok ? "" : " BARRIER_TIMEOUT") << std::endl;
    trials.push_back(std::move(trial));
  };
  auto cell = [&](int64_t idle) {
    unsigned votes = 0, repeats = 0;
    for (const Trial &trial : trials)
      if (trial.idle_cycles == idle) {
        ++repeats;
        votes += triggered(trial.result);
      }
    return std::make_pair(votes, repeats);
  };
  auto triggers_at = [&](uint64_t idle) {
    auto [votes, repeats] = cell((int64_t)idle);
    return majority(votes, repeats);
  };

  for (unsigned repeat = 1; repeat <= config.repeats; ++repeat) {
    std::vector<int64_t> batch(values.begin(), values.end());
    batch.push_back(-1);
    std::shuffle(batch.begin(), batch.end(), rng);
    for (int64_t idle : batch) run_one(idle, repeat, "coarse");
  }

  bool reference_triggers = triggers_at(0);
  auto [baseline_votes, baseline_repeats] = cell(-1);
  bool baseline_triggers = majority(baseline_votes, baseline_repeats);
  bool found = false, monotone = true;
  uint64_t last_triggering = 0, first_clear = 0;
  unsigned refine_tests = 0;
  if (reference_triggers) {
    for (size_t i = 1; i < values.size(); ++i) {
      if (!found && !triggers_at(values[i])) {
        found = true;
        last_triggering = values[i - 1];
        first_clear = values[i];
      } else if (found && triggers_at(values[i])) {
        monotone = false;
      }
    }
    if (found && config.idle_refine) {
      IdleCutoff narrowed = refine_idle_cutoff(
          last_triggering, first_clear, config.idle_refine, [&](uint64_t idle) {
            ++refine_tests;
            for (unsigned repeat = 1; repeat <= config.repeats; ++repeat)
              run_one((int64_t)idle, repeat, "refine");
            return triggers_at(idle);
          });
      last_triggering = narrowed.last_triggering;
      first_clear = narrowed.first_clear;
    }
  }

  std::map<int64_t, std::vector<const Trial *>> by_idle;
  for (const Trial &trial : trials) by_idle[trial.idle_cycles].push_back(&trial);
  double mhz_min = 1e18, mhz_max = 0;
  {
    auto csv = open_output(directory / "idle_trials.csv");
    csv << "series,idle_cycles,n,repeat,phase,spikes,median,p99,max,secondary_loads,"
           "secondary_cycles,cycles_per_load_per_row,barrier_ok,triggered,sm_mhz,run\n";
    for (const Trial &trial : trials) {
      Stats s = stats(trial.result.latency, threshold);
      double per_load = trial.n && trial.result.secondary_loads
                            ? (double)trial.result.secondary_cycles /
                                  trial.result.secondary_loads
                            : 0.0;
      mhz_min = std::min(mhz_min, trial.result.sm_mhz);
      mhz_max = std::max(mhz_max, trial.result.sm_mhz);
      csv << trial.series << ',' << trial.idle_cycles << ',' << trial.n << ',' << trial.repeat
          << ',' << trial.phase << ',' << s.spikes << ',' << s.median << ',' << s.p99 << ','
          << s.max << ',' << trial.result.secondary_loads << ',' << trial.result.secondary_cycles
          << ',' << (uint64_t)per_load << ',' << trial.result.barrier_ok << ','
          << triggered(trial.result) << ',' << (int)trial.result.sm_mhz << ','
          << trial.run_directory << '\n';
    }
  }
  {
    auto csv = open_output(directory / "idle_sweep.csv");
    csv << "idle_cycles,repeats,votes,triggered,spikes_per_repeat,median_latency_per_repeat,"
           "cycles_per_load_per_row_per_repeat\n";
    for (const auto &[idle, list] : by_idle) {
      if (idle < 0) continue;
      unsigned votes = 0;
      std::vector<unsigned> spikes;
      std::vector<uint32_t> medians;
      std::vector<uint64_t> per_loads;
      for (const Trial *trial : list) {
        Stats s = stats(trial->result.latency, threshold);
        votes += triggered(trial->result);
        spikes.push_back(s.spikes);
        medians.push_back(s.median);
        per_loads.push_back(trial->result.secondary_loads
                                ? trial->result.secondary_cycles /
                                      trial->result.secondary_loads
                                : 0);
      }
      csv << idle << ',' << list.size() << ',' << votes << ','
          << majority(votes, list.size()) << ',' << join(spikes) << ',' << join(medians)
          << ',' << join(per_loads) << '\n';
    }
  }
  {
    auto meta = open_output(directory / "idle_result.txt");
    meta << "reduced_n=" << reduced_n << "\nidle_values=" << join(values, ',')
         << "\nrepeats=" << config.repeats << "\nrefine_steps=" << config.idle_refine
         << "\nrefine_tests=" << refine_tests
         << "\nreference_triggers=" << reference_triggers
         << "\nbaseline_triggers=" << baseline_triggers
         << "\nstops_triggering=" << found
         << "\nlast_triggering_idle=" << (found ? std::to_string(last_triggering) : "none")
         << "\nfirst_clear_idle=" << (found ? std::to_string(first_clear) : "none")
         << "\nmonotone=" << monotone << "\nsm_mhz_min=" << (int)mhz_min
         << "\nsm_mhz_max=" << (int)mhz_max
         << "\nbaseline_median=" << baseline_median << "\nthreshold_cycles=" << threshold
         << "\ncaveats=idle cycles are SM clock cycles spun by lane 0 after each secondary "
            "load (the load itself may still be in flight); cycles_per_load_per_row is the "
            "measured mean load period of a lane; the cutoff is a bracket "
            "(last_triggering_idle, first_clear_idle], not an exact RFM threshold\n";
  }
  std::cout << "rfm_set reference=" << bank.prefix << " idle sweep result: ";
  if (!reference_triggers)
    std::cout << "the idle kernel with 0 idle cycles does not trigger; no cutoff";
  else if (!found)
    std::cout << "still triggers at the largest idle value " << values.back()
              << " cycles; raise RFM_SET_IDLE_MAX";
  else
    std::cout << "triggers at " << last_triggering << " idle cycles per load, stops at "
              << first_clear;
  std::cout << " baseline_triggers=" << baseline_triggers << " monotone=" << monotone
            << std::endl;
  if (!monotone)
    std::cout << "rfm_set reference=" << bank.prefix
              << " WARNING: a larger idle value triggers again after the first non-triggering "
              << "one; the cutoff is not clean (see idle_sweep.csv)" << std::endl;
  if (baseline_triggers)
    std::cout << "rfm_set reference=" << bank.prefix
              << " WARNING: the unloaded baseline triggered during the idle sweep" << std::endl;
  if (mhz_max > 1.1 * mhz_min)
    std::cout << "rfm_set reference=" << bank.prefix << " WARNING: the SM clock varied "
              << (int)mhz_min << ".." << (int)mhz_max
              << " MHz during the idle sweep; cycles are not comparable" << std::endl;
}

// ---------------------------------------------------------------------------
// Sub-bank clustering, ported from subbank_probe_main.cu's stage 1 but run in-place in
// this SAME live allocation (no separate cudaMalloc, no cross-allocation offset reuse).
//
// Experiment::rows() (same_allocation_map.cu) only resolves addresses to a BANK: on this
// GPU each physical bank is split into several sub-banks that share the bank's row buffer
// (so they still conflict and get grouped together) but each keep their own RFM activation
// counter (RAA). Concentrating N warps on rows that are all in ONE sub-bank is what makes
// a small N reliably trigger; spreading the same N rows across sub-banks divides the
// counter pressure between them instead. This clusters a bank's eligible rows into up to
// RFM_SET_SUBBANK_N groups so the usual N sweep/reduce/idle sweep can be run once per
// cluster, instead of once over the whole (unseparated) bank.
//
// Method: round-robin discard+timed-reload two rows at a time (always 2 addresses, so
// every access is a forced row-buffer conflict, i.e. one ACTIVATE) and record the
// cumulative access count at the first latency spike above a calibrated threshold --
// N_trigger(a,b). Two rows in the SAME sub-bank feed one RAA counter, so N_trigger is
// small; two rows in DIFFERENT sub-banks split the ACTs across two counters, so
// N_trigger is roughly double. A sample of representative rows is clustered via
// union-find on pairwise N_trigger (cutoff = 1.5x the global minimum).
//
// As in subbank_probe_main.cu, this is a LATENCY signature (an extra REF/RFM stall), not a
// decoded counter: a repeatable small-vs-large N_trigger split is evidence of (at least)
// two populations among the sampled rows, not proof of true sub-bank identity or an
// observed RAA value. Only representative rows are clustered (not every eligible row), and
// clusters are candidates, like the bank-level row groups themselves.
__global__ void subbank_probe_kernel(uint8_t **agg, uint64_t num_agg, uint64_t max_acts,
                                     uint64_t warmup_acts, uint64_t threshold_clk,
                                     uint64_t confirm_acts, uint64_t *lat_out,
                                     uint64_t *first_spike_out, uint64_t *done_acts_out) {
  uint64_t temp __attribute__((unused));
  uint64_t first_spike = UINT64_MAX;
  uint64_t stop = max_acts;
  uint64_t i = 0;
  for (; i < max_acts && i < stop; ++i) {
    uint8_t *a = agg[i % num_agg];
    asm volatile("discard.global.L2 [%0], 128;" ::"l"(a));
    uint64_t start = clock64();
    asm volatile("ld.u8.global.volatile %0, [%1];" : "=l"(temp) : "l"(a));
    uint64_t end = clock64();
    uint64_t lat = end - start;
    if (lat_out) lat_out[i] = lat;
    if (first_spike == UINT64_MAX && i >= warmup_acts && lat >= threshold_clk) {
      first_spike = i;
      if (confirm_acts != UINT64_MAX) {
        uint64_t candidate = i + 1 + confirm_acts;
        stop = candidate < max_acts ? candidate : max_acts;
      }
    }
  }
  *first_spike_out = first_spike;
  *done_acts_out = i;
}

struct SubbankUnionFind {
  std::vector<uint64_t> parent;
  explicit SubbankUnionFind(uint64_t n) : parent(n) { std::iota(parent.begin(), parent.end(), 0); }
  uint64_t find(uint64_t x) {
    while (parent[x] != x) x = parent[x] = parent[parent[x]];
    return x;
  }
  void unite(uint64_t a, uint64_t b) { parent[find(a)] = find(b); }
};

struct SubbankCluster {
  std::vector<size_t> eligible;  // indices into the bank's groups (same meaning as eligible_rows())
};

// Measures N_trigger once for the given pair of device addresses (first_spike cumulative
// access count, UINT64_MAX if no spike within max_acts). When lat_host is non-null, copies
// back every per-access latency actually recorded (used only for calibration).
inline uint64_t subbank_run_once(uint8_t **agg_dev, uint64_t *lat_dev, uint64_t *first_spike_dev,
                                 uint64_t *done_dev, const std::vector<uint8_t *> &pair,
                                 uint64_t max_acts, uint64_t warmup_acts, uint64_t threshold_clk,
                                 uint64_t confirm_acts, bool record_latency,
                                 std::vector<uint64_t> *lat_host = nullptr) {
  gpuErrchk(cudaMemcpy(agg_dev, pair.data(), sizeof(uint8_t *) * pair.size(),
                       cudaMemcpyHostToDevice));
  subbank_probe_kernel<<<1, 1>>>(agg_dev, pair.size(), max_acts, warmup_acts, threshold_clk,
                                 confirm_acts, record_latency ? lat_dev : nullptr,
                                 first_spike_dev, done_dev);
  gpuErrchk(cudaGetLastError());
  gpuErrchk(cudaDeviceSynchronize());
  uint64_t first_spike = 0, done = 0;
  gpuErrchk(cudaMemcpy(&first_spike, first_spike_dev, sizeof(uint64_t), cudaMemcpyDeviceToHost));
  gpuErrchk(cudaMemcpy(&done, done_dev, sizeof(uint64_t), cudaMemcpyDeviceToHost));
  if (record_latency && lat_host) {
    lat_host->resize(done);
    if (done)
      gpuErrchk(cudaMemcpy(lat_host->data(), lat_dev, sizeof(uint64_t) * done,
                           cudaMemcpyDeviceToHost));
  }
  return first_spike;
}

inline uint64_t subbank_median(std::vector<uint64_t> values) {
  if (values.empty()) return 0;
  std::sort(values.begin(), values.end());
  return values[values.size() / 2];
}

// Clusters `eligible` rows of `groups` into up to config.count sub-banks, writing the
// representative-pair measurements and the resulting clusters under `directory`. Returns
// clusters ordered largest first (subbank_probe_main.cu's "best pump candidate" order).
// Representative addresses are read directly from the live allocation (layout + group
// offset); nothing is reallocated, and row content is left as-is since the pairwise
// timing only depends on the forced discard+reload, not on data pattern.
inline std::vector<SubbankCluster> cluster_subbanks(const Groups &groups,
                                                    const std::vector<size_t> &eligible,
                                                    uint8_t *layout, const SubbankConfig &config,
                                                    const fs::path &directory) {
  uint64_t k_reps = std::min<uint64_t>(config.reps, eligible.size());
  if (k_reps < 2)
    throw std::runtime_error("subbank clustering needs at least 2 eligible rows");
  std::vector<uint64_t> rep(k_reps);
  for (uint64_t k = 0; k < k_reps; ++k)
    rep[k] = k_reps == 1 ? 0 : k * (eligible.size() - 1) / (k_reps - 1);
  rep.erase(std::unique(rep.begin(), rep.end()), rep.end());
  k_reps = rep.size();
  auto address_of = [&](uint64_t rep_index) {
    return layout + groups[eligible[rep[rep_index]]][0];
  };

  uint8_t **agg_dev = nullptr;
  uint64_t *lat_dev = nullptr, *first_spike_dev = nullptr, *done_dev = nullptr;
  uint64_t calib_acts = std::min<uint64_t>(
      config.stage1_acts, std::max<uint64_t>(config.warmup_acts + 50000, 100000));
  gpuErrchk(cudaMalloc(&agg_dev, sizeof(uint8_t *) * 2));
  gpuErrchk(cudaMalloc(&lat_dev, sizeof(uint64_t) * calib_acts));
  gpuErrchk(cudaMalloc(&first_spike_dev, sizeof(uint64_t)));
  gpuErrchk(cudaMalloc(&done_dev, sizeof(uint64_t)));
  auto free_device = [&] {
    cudaFree(lat_dev);
    cudaFree(agg_dev);
    cudaFree(first_spike_dev);
    cudaFree(done_dev);
  };

  // Calibrate the spike threshold on the first representative pair.
  std::vector<uint64_t> calib;
  subbank_run_once(agg_dev, lat_dev, first_spike_dev, done_dev, {address_of(0), address_of(1)},
                   calib_acts, 0, UINT64_MAX, 0, true, &calib);
  if (calib.size() <= config.warmup_acts) {
    free_device();
    throw std::runtime_error("subbank clustering: calibration produced too few samples");
  }
  std::vector<uint64_t> post(calib.begin() + config.warmup_acts, calib.end());
  uint64_t base_med = subbank_median(post);
  std::vector<uint64_t> deviations;
  deviations.reserve(post.size());
  for (uint64_t x : post) deviations.push_back(x > base_med ? x - base_med : base_med - x);
  uint64_t mad = subbank_median(deviations);
  uint64_t threshold_clk = mad > base_med / 50 ? base_med + config.mad_k * mad : base_med * 3 / 2;

  struct PairResult {
    uint64_t i, j, n_trigger;
  };
  std::vector<PairResult> pairs;
  std::vector<std::pair<uint64_t, uint64_t>> pair_ids;
  for (uint64_t i = 0; i < k_reps; ++i)
    for (uint64_t j = i + 1; j < k_reps; ++j) pair_ids.push_back({i, j});
  if (config.pairs > 0 && config.pairs < pair_ids.size()) {
    std::mt19937_64 rng(42);
    std::shuffle(pair_ids.begin(), pair_ids.end(), rng);
    pair_ids.resize(config.pairs);
  }

  auto pairs_file = open_output(directory / "subbank_stage1_pairs.csv");
  pairs_file << "rep_i,rep_j,group_row_i,group_row_j,offset_i,offset_j,n_trigger_acts\n";
  uint64_t min_trigger = UINT64_MAX;
  for (auto &[i, j] : pair_ids) {
    uint64_t n_trigger = subbank_run_once(agg_dev, lat_dev, first_spike_dev, done_dev,
                                         {address_of(i), address_of(j)}, config.stage1_acts,
                                         config.warmup_acts, threshold_clk, config.confirm_acts,
                                         false);
    pairs.push_back({i, j, n_trigger});
    pairs_file << i << ',' << j << ',' << eligible[rep[i]] << ',' << eligible[rep[j]] << ','
              << (uint64_t)(address_of(i) - layout) << ',' << (uint64_t)(address_of(j) - layout)
              << ',' << (n_trigger == UINT64_MAX ? -1 : (int64_t)n_trigger) << '\n';
    if (n_trigger != UINT64_MAX) min_trigger = std::min(min_trigger, n_trigger);
  }
  free_device();
  if (min_trigger == UINT64_MAX)
    throw std::runtime_error("subbank clustering: no representative pair reached a spike "
                             "within RFM_SET_SUBBANK_STAGE1_ACTS; raise it or lower "
                             "RFM_SET_SUBBANK_MAD_K");

  uint64_t cutoff = min_trigger + min_trigger / 2;
  SubbankUnionFind uf(k_reps);
  for (auto &p : pairs)
    if (p.n_trigger != UINT64_MAX && p.n_trigger <= cutoff) uf.unite(p.i, p.j);
  std::map<uint64_t, std::vector<uint64_t>> raw_clusters;
  for (uint64_t k = 0; k < k_reps; ++k) raw_clusters[uf.find(k)].push_back(k);

  std::vector<SubbankCluster> clusters;
  for (auto &[root, members] : raw_clusters) {
    SubbankCluster cluster;
    for (uint64_t member : members) cluster.eligible.push_back(eligible[rep[member]]);
    clusters.push_back(std::move(cluster));
  }
  std::sort(clusters.begin(), clusters.end(),
           [](const SubbankCluster &a, const SubbankCluster &b) {
             return a.eligible.size() > b.eligible.size();
           });

  {
    auto clusters_file = open_output(directory / "subbanks.csv");
    clusters_file << "subbank_label,group_row,offset\n";
    for (size_t s = 0; s < clusters.size(); ++s)
      for (size_t row : clusters[s].eligible)
        clusters_file << s << ',' << row << ',' << groups[row][0] << '\n';
  }
  {
    auto meta = open_output(directory / "subbank_protocol.txt");
    meta << "representative_rows=" << k_reps << "\nmin_n_trigger=" << min_trigger
        << "\ncutoff=" << cutoff << "\nclusters=" << clusters.size() << "\ncluster_sizes=";
    for (size_t s = 0; s < clusters.size(); ++s) meta << (s ? "," : "") << clusters[s].eligible.size();
    meta << "\nthreshold_clk=" << threshold_clk << "\nbase_median_clk=" << base_med
        << "\nmad_clk=" << mad << "\nwarmup_acts=" << config.warmup_acts
        << "\nstage1_acts=" << config.stage1_acts << "\nconfirm_acts=" << config.confirm_acts
        << "\ncaveats=clusters come from pairwise latency-spike timing (N_trigger), not a "
           "decoded RAA counter; only representative rows are clustered, not every eligible "
           "row; a cluster is a candidate sub-bank, not a verified one\n";
  }
  std::cout << "subbank_cluster representative_rows=" << k_reps << " min_n_trigger=" << min_trigger
            << " cutoff=" << cutoff << " clusters=" << clusters.size() << " sizes=";
  for (size_t s = 0; s < clusters.size(); ++s) std::cout << (s ? "," : "") << clusters[s].eligible.size();
  std::cout << std::endl;
  return clusters;
}

// ---------------------------------------------------------------------------
// Hammer+bit-flip verification of a confirmed reduced set.
//
// The N sweep/reduction above finds that loading `aggressor_group_rows` concurrently
// (one warp per row) produces a repeatable LATENCY signature on `primary_row` -- but
// that is a timing effect, not a data-integrity one. This reuses the project's existing
// hammer+verify path (set_rows/evict_L2cache/start_multi_warp_hammer/verify_all_content,
// the same primitives hammer_bank() uses) to check whether actually HAMMERING those same
// rows (instead of just loading them for the latency trace) flips any bits in the primary
// row (and optionally a few index-adjacent neighbor rows). num_warp/num_thread are chosen
// so that, aggressor count permitting, each warp hammers exactly one aggressor row --
// the same one-warp-per-row concurrency shape the reduced set was found under (see
// warp_simple_hammer_kernel's threadId_in_warp + warpId * num_thread address indexing).
//
// IMPORTANT: this does not establish that aggressor_group_rows are physically ADJACENT to
// primary_row in DRAM -- only that they are candidate same-bank (or same-sub-bank) rows
// whose concurrent load produces a latency signature. Classic RowHammer charge-leakage
// disturbance requires immediate physical row adjacency, which this pipeline has not
// verified; a flip found here is an interesting empirical result connecting the latency
// probe to real data corruption, but a NEGATIVE result does not rule out a RowHammer
// vulnerability using different (truly adjacent) aggressor rows. The optional neighbor
// victims (victim_radius > 0) reuse the same index-adjacency heuristic as hammer_bank()'s
// own get_sequential_victims, which is itself unverified.
inline void verify_hammer_bank(const BankRows &bank, size_t primary_row,
                               const std::vector<size_t> &aggressor_group_rows,
                               uint8_t *layout, uint64_t pattern_step, const Config &config,
                               const fs::path &directory) {
  const HammerConfig &hammer_config = config.hammer;
  if (aggressor_group_rows.empty()) return;

  // Build a RowList whose index i matches bank.groups[i] exactly (so primary_row and
  // aggressor_group_rows, both indices into bank.groups, can be used directly); groups
  // smaller than row_size are left as an empty placeholder row (invalid as a victim or
  // aggressor -- the reduced set is always valid since it comes from the eligible rows).
  RowList rows(bank.groups.size());
  for (size_t i = 0; i < bank.groups.size(); ++i) {
    if (bank.groups[i].size() < config.row_size) continue;
    Row row;
    for (size_t k = 0; k < config.row_size; ++k) row.push_back(layout + bank.groups[i][k]);
    rows[i] = std::move(row);
  }

  std::vector<uint64_t> aggressors(aggressor_group_rows.begin(), aggressor_group_rows.end());
  std::sort(aggressors.begin(), aggressors.end());
  std::vector<uint64_t> victims = {(uint64_t)primary_row};
  for (unsigned r = 1; r <= hammer_config.victim_radius; ++r)
    for (int64_t sign : {(int64_t)-1, (int64_t)1}) {
      int64_t index = (int64_t)primary_row + sign * 2 * (int64_t)r;
      if (index < 0 || (size_t)index >= rows.size() || rows[(size_t)index].empty()) continue;
      if (std::binary_search(aggressors.begin(), aggressors.end(), (uint64_t)index)) continue;
      victims.push_back((uint64_t)index);
    }

  size_t agg_count = aggressors.size();
  unsigned num_warp = (unsigned)std::min<size_t>(agg_count, max_warps_per_block);
  unsigned num_thread = (unsigned)((agg_count + num_warp - 1) / num_warp);
  if (num_thread > warp_size)
    throw std::runtime_error("verify_hammer_bank: reduced set too large for one warp per "
                             "row (aggressor count exceeds 32 x 32)");

  auto log = open_output(directory / "hammer_verify.txt");
  log << "primary_group_row=" << primary_row << "\naggressor_group_rows=" << join(aggressors)
      << "\nvictim_group_rows=" << join(victims) << "\niterations=" << hammer_config.iterations
      << "\nnum_warp=" << num_warp << "\nnum_thread=" << num_thread
      << "\ndelay_list=" << join(hammer_config.delay_list) << "\nperiod=" << hammer_config.period
      << "\ncaveats=aggressor_group_rows are candidate same-bank rows from the RFM reduced "
         "set, not verified physically-adjacent rows; victim_group_rows beyond the primary "
         "reuse the same unverified index-adjacency heuristic as hammer_bank(); a flip is "
         "evidence of disturbance with THIS aggressor set, a lack of one does not rule out "
         "RowHammer with different (truly adjacent) aggressors; delay values are not a "
         "calibrated refresh-sync delay unless you derived them with Step 2's sync_delay "
         "tooling first\n";
  std::cout << "rfm_set reference=" << bank.prefix << " hammer_verify primary=" << primary_row
            << " aggressors=" << join(aggressors) << " victims=" << join(victims)
            << " num_warp=" << num_warp << " num_thread=" << num_thread
            << " delay_list=" << join(hammer_config.delay_list) << std::endl;

  unsigned flips = 0, attempts = 0;
  bool stop = false;
  for (uint64_t delay : hammer_config.delay_list) {
    if (stop) break;
    for (unsigned repeat = 1; repeat <= hammer_config.repeats; ++repeat) {
      ++attempts;
      set_rows(rows, victims, MEM_PAT::VICTIM_PAT, pattern_step);
      set_rows(rows, aggressors, MEM_PAT::AGGRES_PAT, pattern_step);
      evict_L2cache(layout);
      clear_L2cache_rows(rows, victims, pattern_step);
      start_simple_hammer(rows, aggressors, 1);  // warm-up, discarded (matches hammer_bank())
      uint64_t time = start_multi_warp_hammer(rows, aggressors, hammer_config.iterations,
                                              num_warp, num_thread, aggressors.size(), delay,
                                              hammer_config.period);
      bool flip = verify_all_content(rows, victims, aggressors, pattern_step, MEM_PAT::VICTIM_PAT);
      flips += flip;
      log << "delay=" << delay << " repeat=" << repeat << '/' << hammer_config.repeats
          << " time_ns=" << time << " bitflips=" << (flip ? 1 : 0) << '\n';
      std::cout << "rfm_set reference=" << bank.prefix << " hammer_verify delay=" << delay
                << " repeat=" << repeat << "/" << hammer_config.repeats
                << " bitflips=" << (flip ? "yes" : "no") << " time_ns=" << time << std::endl;
      if (flip && hammer_config.stop_on_flip) { stop = true; break; }
    }
  }
  std::cout << "rfm_set reference=" << bank.prefix << " hammer_verify flips_found=" << flips
            << "/" << attempts << std::endl;
}

// Returns true if the full set triggered RFM-like spikes.
inline bool run_bank(const BankRows &bank, const BankRows *other, uint8_t *layout,
                     uint64_t pattern_step, const fs::path &directory, const Config &config) {
  fs::create_directories(directory / "runs");
  auto eligible = eligible_rows(bank.groups, config.row_size);
  std::cout << "rfm_set reference=" << bank.prefix << " eligible_rows=" << eligible.size()
            << std::endl;
  if (eligible.size() < 2) {
    std::cout << "rfm_set reference=" << bank.prefix
              << " skipped: needs at least 2 rows with exactly " << config.row_size
              << " members" << std::endl;
    return false;
  }
  size_t primary_position = config.primary_row >= 0 ? (size_t)config.primary_row
                                                    : eligible.size() / 2;
  if (primary_position >= eligible.size())
    throw std::invalid_argument("RFM_SET_PRIMARY_ROW is beyond the eligible rows");
  size_t primary_row = eligible[primary_position];
  std::vector<size_t> pool;
  for (size_t row : eligible)
    if (row != primary_row) pool.push_back(row);
  std::mt19937_64 rng(config.seed);
  std::shuffle(pool.begin(), pool.end(), rng);
  unsigned max_n = std::min<size_t>(config.max_n, pool.size());
  pool.resize(max_n);
  uint64_t primary_offset = bank.groups[primary_row][0];
  std::vector<uint64_t> same_offsets;
  for (size_t row : pool) same_offsets.push_back(bank.groups[row][0]);

  std::vector<unsigned> n_list;
  if (config.n_list.empty())
    for (unsigned n = 1; n < max_n; n *= 2) n_list.push_back(n);
  for (unsigned n : config.n_list)
    if (n <= max_n) n_list.push_back(n);
  n_list.push_back(max_n);
  std::sort(n_list.begin(), n_list.end());
  n_list.erase(std::unique(n_list.begin(), n_list.end()), n_list.end());

  std::vector<size_t> control_pool;
  std::vector<uint64_t> control_offsets;
  if (config.control && other) {
    for (size_t row : eligible_rows(other->groups, config.row_size)) control_pool.push_back(row);
    std::shuffle(control_pool.begin(), control_pool.end(), rng);
    control_pool.resize(std::min<size_t>(control_pool.size(), max_n));
    for (size_t row : control_pool) control_offsets.push_back(other->groups[row][0]);
  }

  {
    auto rows = open_output(directory / "rows.csv");
    rows << "role,bank,group_row,offset\n";
    rows << "primary," << bank.prefix << ',' << primary_row << ',' << primary_offset << '\n';
    for (size_t i = 0; i < pool.size(); ++i)
      rows << "secondary_" << i << ',' << bank.prefix << ',' << pool[i] << ','
           << same_offsets[i] << '\n';
    for (size_t i = 0; i < control_pool.size(); ++i)
      rows << "control_" << i << ',' << other->prefix << ',' << control_pool[i] << ','
           << control_offsets[i] << '\n';
  }

  Probe probe(layout, config.samples, max_n, config.max_loads);
  const void *primary_address = layout + primary_offset;
  auto launch = [&](const std::vector<uint64_t> &offsets,
                    std::optional<uint64_t> idle_cycles = std::nullopt) {
    Result result = probe.run(primary_offset, offsets, idle_cycles);
    if (config.pause_ms)
      std::this_thread::sleep_for(std::chrono::milliseconds(config.pause_ms));
    return result;
  };
  auto take = [](const std::vector<uint64_t> &all, unsigned n) {
    return std::vector<uint64_t>(all.begin(), all.begin() + n);
  };

  launch({});  // warm-up, discarded
  struct Job {
    const char *series;
    unsigned n;
  };
  std::vector<Trial> trials;
  for (unsigned repeat = 1; repeat <= config.repeats; ++repeat) {
    std::vector<Job> batch = {{"baseline", 0}};
    for (unsigned n : n_list) batch.push_back({"same_bank", n});
    for (unsigned n : n_list)
      if (n <= control_offsets.size()) batch.push_back({"other_bank", n});
    if (!control_offsets.empty() && control_offsets.size() < max_n &&
        std::find(n_list.begin(), n_list.end(), (unsigned)control_offsets.size()) == n_list.end())
      batch.push_back({"other_bank", (unsigned)control_offsets.size()});
    std::shuffle(batch.begin(), batch.end(), rng);
    for (const Job &job : batch) {
      bool control_series = std::string(job.series) == "other_bank";
      Trial trial{job.series, job.n, repeat, {}, run_name(job.series, job.n, repeat)};
      trial.result = launch(job.n == 0 ? std::vector<uint64_t>{}
                                       : take(control_series ? control_offsets : same_offsets, job.n));
      save_run(directory / "runs", trial, primary_address);
      std::cout << "rfm_set reference=" << bank.prefix << " " << trial.run_directory
                << " loads=" << trial.result.secondary_loads
                << (trial.result.barrier_ok ? "" : " BARRIER_TIMEOUT") << std::endl;
      trials.push_back(std::move(trial));
    }
  }

  std::vector<uint32_t> baseline;
  for (const Trial &trial : trials)
    if (trial.series == "baseline")
      baseline.insert(baseline.end(), trial.result.latency.begin(), trial.result.latency.end());
  uint32_t baseline_median = stats(baseline, 0).median;
  uint32_t threshold = config.threshold ? (uint32_t)config.threshold
                                        : std::max<uint32_t>(1500, 3 * baseline_median);
  auto is_trigger = [&](const Result &result) {
    return trigger_rule(result, config, threshold, baseline_median, config.shift_percent);
  };
  // Stricter rule for the reduction stage; also decides the "triggered" column of the
  // reduced-set confirmation trials.
  auto is_reduce_trigger = [&](const Result &result) {
    return trigger_rule(result, config, threshold, baseline_median,
                        config.reduce_shift_percent);
  };
  auto majority = [&](unsigned votes) { return votes * 2 > config.repeats; };

  auto trial_csv = open_output(directory / "trials.csv");
  trial_csv << "series,n,repeat,spikes,median,p99,max,secondary_loads,observer_sm,"
               "secondary_blocks,secondary_blocks_on_observer_sm,barrier_ok,triggered,"
               "sm_mhz,run\n";
  auto write_trial = [&](const Trial &trial) {
    Stats s = stats(trial.result.latency, threshold);
    bool triggered = trial.series == "reduced" ? is_reduce_trigger(trial.result)
                                               : is_trigger(trial.result);
    trial_csv << trial.series << ',' << trial.n << ',' << trial.repeat << ',' << s.spikes
              << ',' << s.median << ',' << s.p99 << ',' << s.max << ','
              << trial.result.secondary_loads << ',' << trial.result.observer_sm << ','
              << trial.result.secondary_blocks << ','
              << trial.result.secondary_blocks_on_observer_sm << ','
              << trial.result.barrier_ok << ',' << triggered << ','
              << (int)trial.result.sm_mhz << ',' << trial.run_directory << '\n';
    trial_csv.flush();
  };
  for (const Trial &trial : trials) write_trial(trial);

  struct Cell {
    unsigned votes = 0, repeats = 0, invalid = 0;
    std::vector<unsigned> spikes;
    std::vector<uint32_t> medians;
  };
  std::map<std::pair<std::string, unsigned>, Cell> cells;
  for (const Trial &trial : trials) {
    Cell &cell = cells[{trial.series, trial.n}];
    ++cell.repeats;
    cell.votes += is_trigger(trial.result);
    cell.invalid += !trial.result.barrier_ok;
    Stats s = stats(trial.result.latency, threshold);
    cell.spikes.push_back(s.spikes);
    cell.medians.push_back(s.median);
  }
  {
    auto summary = open_output(directory / "sweep_summary.csv");
    summary << "series,n,repeats,votes,triggered,invalid_trials,spikes_per_repeat,"
               "median_latency_per_repeat\n";
    for (const auto &[key, cell] : cells)
      summary << key.first << ',' << key.second << ',' << cell.repeats << ',' << cell.votes
              << ',' << (cell.votes * 2 > cell.repeats) << ',' << cell.invalid << ','
              << join(cell.spikes) << ',' << join(cell.medians) << '\n';
  }
  bool baseline_triggers = majority(cells[{"baseline", 0}].votes);
  bool full_triggers = majority(cells[{"same_bank", max_n}].votes);
  unsigned smallest_sweep = 0;
  for (unsigned n : n_list)
    if (majority(cells[{"same_bank", n}].votes)) {
      smallest_sweep = n;
      break;
    }
  unsigned control_votes = 0, control_cells = 0;
  for (const auto &[key, cell] : cells)
    if (key.first == "other_bank") {
      ++control_cells;
      control_votes += majority(cell.votes);
    }
  double mhz_min = 1e18, mhz_max = 0;
  for (const Trial &trial : trials) {
    mhz_min = std::min(mhz_min, trial.result.sm_mhz);
    mhz_max = std::max(mhz_max, trial.result.sm_mhz);
  }
  bool clock_unstable = mhz_max > 1.1 * mhz_min;
  {
    auto meta = open_output(directory / "protocol.txt");
    meta << "kernel=rfm_set_trace: 1 observer thread + N warps (lane 0 only)\n"
         << "sm_mhz_min=" << (int)mhz_min << "\nsm_mhz_max=" << (int)mhz_max << '\n'
         << "bank_reference=" << bank.prefix << "\nprimary_group_row=" << primary_row
         << "\nprimary_offset=" << primary_offset << "\nfull_set_n=" << max_n
         << "\nn_list=" << join(n_list, ',') << "\nsamples=" << config.samples
         << "\nrepeats=" << config.repeats << "\nbaseline_median=" << baseline_median
         << "\nthreshold_cycles=" << threshold << "\nmin_spikes=" << config.min_spikes
         << "\nshift_percent=" << config.shift_percent
         << "\nreduce_shift_percent=" << config.reduce_shift_percent
         << "\nthreshold_source=" << (config.threshold ? "user" : "auto") << "\nseed="
         << config.seed << "\ncontrol_bank=" << (control_offsets.empty() ? "none" : other->prefix)
         << "\ntrigger_rule=(spikes>=min_spikes OR median>=shift_percent% of baseline "
            "median) in a strict majority of repeats; the reduction stage (reduced "
            "series, minimal_set.csv, idle sweep) uses reduce_shift_percent instead\n"
         << "caveats=rows are candidate rows (not verified); a trigger is a latency "
            "signature, not proof of RFM; latencies are SM cycles so a varying SM clock "
            "(see sm_mhz_min/max) changes them\n";
  }
  std::cout << "rfm_set reference=" << bank.prefix << " threshold=" << threshold
            << " baseline_median=" << baseline_median
            << " sm_mhz=" << (int)mhz_min << ".." << (int)mhz_max
            << " baseline_triggers=" << baseline_triggers
            << " full_n=" << max_n << " full_triggers=" << full_triggers
            << " smallest_sweep_n=" << smallest_sweep
            << " control_cells_triggering=" << control_votes << "/" << control_cells
            << std::endl;
  if (clock_unstable)
    std::cout << "rfm_set reference=" << bank.prefix
              << " WARNING: the SM clock varied " << (int)mhz_min << ".." << (int)mhz_max
              << " MHz between trials; latencies are in SM cycles, so trials are not "
              << "comparable (idle gaps between trials, e.g. RFM_SET_PAUSE_MS, let the "
              << "GPU downclock)" << std::endl;
  for (const auto &[key, cell] : cells)
    std::cout << "  " << key.first << " n=" << key.second << " votes=" << cell.votes << "/"
              << cell.repeats << " spikes=" << join(cell.spikes, ',') << std::endl;

  if (!config.reduce || !full_triggers || baseline_triggers) {
    if (config.reduce && baseline_triggers)
      std::cout << "rfm_set reference=" << bank.prefix
                << " reduction skipped: the unloaded baseline already triggers" << std::endl;
    else if (config.reduce && !full_triggers)
      std::cout << "rfm_set reference=" << bank.prefix
                << " reduction skipped: the full set did not trigger" << std::endl;
    return full_triggers && !baseline_triggers;
  }
  // The reducer assumes the full set triggers, so it must meet the reduction rule too.
  unsigned full_reduce_votes = 0, full_reduce_repeats = 0;
  for (const Trial &trial : trials)
    if (trial.series == "same_bank" && trial.n == max_n) {
      ++full_reduce_repeats;
      full_reduce_votes += is_reduce_trigger(trial.result);
    }
  if (full_reduce_votes * 2 <= full_reduce_repeats) {
    std::cout << "rfm_set reference=" << bank.prefix
              << " reduction skipped: the full set (N=" << max_n << ") triggers under the "
              << "sweep rule but only " << full_reduce_votes << "/" << full_reduce_repeats
              << " repeats meet the reduction rule (median >= " << config.reduce_shift_percent
              << "% of baseline, or the spike rule); lower RFM_SET_REDUCE_SHIFT_PERCENT or "
              << "raise RFM_SET_MAX_N" << std::endl;
    return true;
  }

  struct Test {
    unsigned votes;
    std::vector<unsigned> spikes;
  };
  std::vector<Test> tests;
  auto subset = [&](const std::vector<size_t> &members) {
    std::vector<uint64_t> offsets;
    for (size_t member : members) offsets.push_back(same_offsets[member]);
    return offsets;
  };
  auto triggers = [&](const std::vector<size_t> &members) {
    Test test{0, {}};
    auto offsets = subset(members);
    for (unsigned repeat = 0; repeat < config.repeats; ++repeat) {
      Result result = launch(offsets);
      test.votes += is_reduce_trigger(result);
      test.spikes.push_back(stats(result.latency, threshold).spikes);
    }
    tests.push_back(test);
    return majority(test.votes);
  };
  std::vector<size_t> everyone(max_n);
  std::iota(everyone.begin(), everyone.end(), 0);
  std::vector<ReductionStep> steps;
  std::vector<size_t> reduced = reduce_set(everyone, triggers, &steps);
  {
    auto reduction = open_output(directory / "reduction.csv");
    reduction << "step,chunk,executed,accepted,candidate_size,removed_members,votes,spikes\n";
    size_t executed = 0;
    for (size_t i = 0; i < steps.size(); ++i) {
      const ReductionStep &step = steps[i];
      reduction << i << ',' << step.chunk << ',' << step.executed << ',' << step.accepted
                << ',' << step.size_after << ',' << join(step.removed) << ',';
      if (step.executed)
        reduction << tests[executed].votes << ',' << join(tests[executed++].spikes);
      else
        reduction << ',';
      reduction << '\n';
    }
  }

  // Re-measure the reduced set with extra repeats, then check each member is needed.
  unsigned confirm = 2 * config.repeats, confirm_votes = 0;
  std::vector<unsigned> confirm_spikes;
  for (unsigned repeat = 1; repeat <= confirm; ++repeat) {
    Trial trial{"reduced", (unsigned)reduced.size(), repeat, launch(subset(reduced)),
                run_name("reduced", reduced.size(), repeat)};
    save_run(directory / "runs", trial, primary_address);
    write_trial(trial);
    confirm_votes += is_reduce_trigger(trial.result);
    confirm_spikes.push_back(stats(trial.result.latency, threshold).spikes);
  }
  auto minimal = open_output(directory / "minimal_set.csv");
  minimal << "member,group_row,offset,votes_without,repeats,needed\n";
  unsigned needed_count = 0;
  std::vector<unsigned> votes_without(reduced.size());
  for (size_t i = 0; i < reduced.size(); ++i) {
    std::vector<size_t> without;
    for (size_t j = 0; j < reduced.size(); ++j)
      if (j != i) without.push_back(reduced[j]);
    unsigned votes = 0;
    if (!without.empty()) {
      auto offsets = subset(without);
      for (unsigned repeat = 0; repeat < confirm; ++repeat)
        votes += is_reduce_trigger(launch(offsets));
    }
    bool needed = without.empty() || votes * 2 <= confirm;
    needed_count += needed;
    votes_without[i] = votes;
    minimal << reduced[i] << ',' << pool[reduced[i]] << ',' << same_offsets[reduced[i]]
            << ',' << votes << ',' << confirm << ',' << needed << '\n';
  }
  std::cout << "rfm_set reference=" << bank.prefix << " reduction full_n=" << max_n
            << " minimal_n=" << reduced.size() << " tests=" << tests.size()
            << " reduced_votes=" << confirm_votes << "/" << confirm
            << " reduced_spikes=" << join(confirm_spikes, ',')
            << " members_needed_on_retest=" << needed_count << "/" << reduced.size()
            << std::endl;
  if (confirm_votes * 4 < confirm * 3)
    std::cout << "rfm_set reference=" << bank.prefix
              << " WARNING: the reduced set re-triggered in only " << confirm_votes << "/"
              << confirm << " confirmation trials; it sits at the detection threshold, so "
              << "treat minimal_n as marginal (raise RFM_SET_REPEATS, or tune "
              << "RFM_SET_MIN_SPIKES / RFM_SET_REDUCE_SHIFT_PERCENT)"
              << std::endl;

  // The reduced set's group-row indices (into bank.groups), used below and by the
  // hammer-verify step; `expanded` is populated instead when extension finds extra members.
  std::vector<size_t> reduced_group_rows;
  for (size_t member : reduced) reduced_group_rows.push_back(pool[member]);
  std::sort(reduced_group_rows.begin(), reduced_group_rows.end());
  std::vector<size_t> aggressor_group_rows = reduced_group_rows;
  bool reduction_confirmed = confirm_votes * 2 > confirm;

  // Extended same-RFM-group row discovery: the reduced set only came from a sample of up
  // to max_n eligible rows (`pool`). This tests every OTHER eligible row in the bank by
  // adding it to a "core" subset of the reduced set, checking whether the result triggers.
  //
  // The core must NOT trigger on its own, or every candidate would trivially "pass" (any
  // superset of an already-triggering set should trigger too, under this probe's own
  // monotonicity assumption). A single dropped member is not always enough: some reduced
  // sets have slack, where multiple members are each individually removable (just not
  // all at once) -- e.g. a 5-member set where every single member's removal still leaves
  // a majority-triggering 4-member subset. So members are dropped one at a time, starting
  // with the least essential (highest votes_without in the per-member retest above), and
  // after each drop the remaining core is RE-TESTED (not assumed) until it stops
  // triggering on its own. In the worst case this drops every member, degrading to
  // testing each candidate row alone against an empty (baseline) core.
  if (config.extend.enabled) {
    if (!reduction_confirmed)
      std::cout << "rfm_set reference=" << bank.prefix
                << " extend skipped: the reduced set does not re-trigger in a majority of "
                << "confirmation trials" << std::endl;
    else {
      unsigned extend_repeats = config.extend.repeats ? config.extend.repeats : config.repeats;
      std::vector<size_t> drop_order(reduced.size());
      std::iota(drop_order.begin(), drop_order.end(), 0);
      std::sort(drop_order.begin(), drop_order.end(), [&](size_t a, size_t b) {
        return votes_without[a] > votes_without[b];
      });
      std::vector<bool> excluded(reduced.size(), false);
      auto core_members = [&] {
        std::vector<size_t> members;
        for (size_t i = 0; i < reduced.size(); ++i)
          if (!excluded[i]) members.push_back(reduced[i]);
        return members;
      };
      bool core_triggers = true;
      unsigned core_votes = extend_repeats;
      for (size_t idx : drop_order) {
        excluded[idx] = true;
        auto offsets = subset(core_members());
        unsigned votes = 0;
        for (unsigned repeat = 0; repeat < extend_repeats; ++repeat)
          votes += is_reduce_trigger(launch(offsets));
        core_votes = votes;
        core_triggers = votes * 2 > extend_repeats;
        if (!core_triggers) break;
      }
      std::vector<size_t> core = core_members();
      std::vector<size_t> core_group_rows;
      for (size_t member : core) core_group_rows.push_back(pool[member]);
      std::vector<size_t> candidates;
      for (size_t row : eligible)
        if (row != primary_row &&
            !std::binary_search(reduced_group_rows.begin(), reduced_group_rows.end(), row))
          candidates.push_back(row);
      {
        auto core_log = open_output(directory / "extend_core.txt");
        core_log << "reduced_n=" << reduced.size() << "\ncore_n=" << core.size()
                 << "\ndropped_n=" << (reduced.size() - core.size())
                 << "\ncore_group_rows=" << join(core_group_rows)
                 << "\ncore_votes=" << core_votes << "\nextend_repeats=" << extend_repeats
                 << "\ncore_triggers_alone=" << core_triggers
                 << "\ncaveats=the core is shrunk only until it empirically stops "
                    "triggering by itself (not assumed from the single-member retest), so "
                    "candidate rows are tested against a context that cannot pass on its "
                    "own; an empty core means every reduced-set member was individually "
                    "removable and candidates are tested alone\n";
      }
      std::cout << "rfm_set reference=" << bank.prefix << " extend core_n=" << core.size()
                << "/" << reduced.size() << " (dropped " << (reduced.size() - core.size())
                << " to reach a non-self-triggering core) candidates=" << candidates.size()
                << std::endl;
      auto extend_csv = open_output(directory / "extended_set.csv");
      extend_csv << "group_row,offset,votes,repeats,same_group\n";
      std::vector<size_t> same_group;
      for (size_t candidate_row : candidates) {
        auto offsets = subset(core);
        offsets.push_back(bank.groups[candidate_row][0]);
        unsigned votes = 0;
        for (unsigned repeat = 0; repeat < extend_repeats; ++repeat)
          votes += is_reduce_trigger(launch(offsets));
        bool matches = votes * 2 > extend_repeats;
        extend_csv << candidate_row << ',' << bank.groups[candidate_row][0] << ',' << votes
                   << ',' << extend_repeats << ',' << matches << '\n';
        if (matches) same_group.push_back(candidate_row);
      }
      aggressor_group_rows = reduced_group_rows;
      aggressor_group_rows.insert(aggressor_group_rows.end(), same_group.begin(),
                                  same_group.end());
      std::sort(aggressor_group_rows.begin(), aggressor_group_rows.end());
      {
        auto expanded_file = open_output(directory / "expanded_set.csv");
        expanded_file << "group_row,offset,source\n";
        for (size_t row : reduced_group_rows)
          expanded_file << row << ',' << bank.groups[row][0] << ",reduced\n";
        for (size_t row : same_group)
          expanded_file << row << ',' << bank.groups[row][0] << ",extended\n";
      }
      std::cout << "rfm_set reference=" << bank.prefix << " extend same_group="
                << same_group.size() << "/" << candidates.size() << " expanded_n="
                << aggressor_group_rows.size() << std::endl;
    }
  }

  if (config.idle_enabled()) {
    if (!reduction_confirmed) {
      std::cout << "rfm_set reference=" << bank.prefix
                << " idle sweep skipped: the reduced set does not re-trigger in a "
                << "majority of confirmation trials" << std::endl;
      return true;
    }
    run_idle_sweep(bank, subset(reduced), reduced.size(), primary_address, directory,
                   config, rng, threshold, baseline_median, launch);
  }
  if (config.hammer.enabled) {
    if (!reduction_confirmed)
      std::cout << "rfm_set reference=" << bank.prefix
                << " hammer_verify skipped: the reduced set does not re-trigger in a "
                << "majority of confirmation trials" << std::endl;
    else
      verify_hammer_bank(bank, primary_row, aggressor_group_rows, layout, pattern_step, config,
                        directory);
  }
  return true;
}

inline void run_all(const std::vector<BankRows> &banks, uint8_t *layout, uint64_t pattern_step,
                    const fs::path &output, const Config &config) {
  for (size_t i = 0; i < banks.size(); ++i) {
    const BankRows *other = banks.size() > 1 ? &banks[(i + 1) % banks.size()] : nullptr;
    if (!config.subbank.enabled()) {
      run_bank(banks[i], other, layout, pattern_step, output / ("rfm_set_" + banks[i].prefix),
              config);
      continue;
    }
    auto eligible = eligible_rows(banks[i].groups, config.row_size);
    if (eligible.size() < 2) {
      std::cout << "rfm_set reference=" << banks[i].prefix
                << " subbank clustering skipped: needs at least 2 rows with exactly "
                << config.row_size << " members" << std::endl;
      continue;
    }
    fs::path cluster_directory = output / ("rfm_set_" + banks[i].prefix + "_clusters");
    fs::create_directories(cluster_directory);
    auto clusters =
        cluster_subbanks(banks[i].groups, eligible, layout, config.subbank, cluster_directory);
    unsigned limit = std::min<unsigned>(config.subbank.count, (unsigned)clusters.size());
    for (unsigned c = 0; c < limit; ++c) {
      if (clusters[c].eligible.size() < 2) {
        std::cout << "rfm_set reference=" << banks[i].prefix << " subbank=" << c
                  << " skipped: only " << clusters[c].eligible.size()
                  << " eligible row(s) in this cluster" << std::endl;
        continue;
      }
      Groups cluster_groups;
      for (size_t row : clusters[c].eligible) cluster_groups.push_back(banks[i].groups[row]);
      BankRows cluster_bank{banks[i].prefix + "_subbank" + std::to_string(c),
                            std::move(cluster_groups)};
      run_bank(cluster_bank, other, layout, pattern_step,
              output / ("rfm_set_" + cluster_bank.prefix), config);
    }
  }
}

}  // namespace rfm_set
