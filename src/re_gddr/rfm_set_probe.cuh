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
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>
#include <random>
#include <sstream>
#include <thread>

namespace rfm_set {

using Groups = std::vector<std::vector<uint64_t>>;

constexpr unsigned warp_size = 32;
constexpr unsigned max_warps_per_block = 32;
constexpr uint64_t barrier_timeout_cycles = 2000000000ull;

struct Control {
  unsigned arrived;
  unsigned done;
  unsigned barrier_timeout;
  unsigned checksum;
  unsigned long long secondary_loads;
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
__global__ void rfm_set_trace(volatile uint32_t *primary, uint8_t *layout,
                              const uint64_t *offsets, unsigned n,
                              unsigned samples, uint64_t max_loads,
                              Control *control, uint32_t *latencies,
                              uint32_t *sm_ids, unsigned long long *timing) {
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
  #pragma unroll 1
  for (; k < max_loads; ++k) {
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(temp) : "l"(address));
    asm volatile("discard.global.L2 [%0], 128;" : "+l"(address));
    if ((k & 31) == 31 && *reinterpret_cast<volatile unsigned *>(&control->done)) {
      ++k;
      break;
    }
  }
  atomicXor(&control->checksum, temp);
  atomicAdd(&control->secondary_loads, (unsigned long long)k);
}

struct Result {
  std::vector<uint32_t> latency;
  uint64_t secondary_loads = 0;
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

  Result run(uint64_t primary_offset, const std::vector<uint64_t> &offsets) {
    unsigned n = offsets.size();
    if (n > max_n_) throw std::invalid_argument("more secondaries than allocated");
    unsigned warps = n ? std::min(n, max_warps_per_block) : 1;
    unsigned secondary_blocks = n ? (n + warps - 1) / warps : 0;
    unsigned grid = 1 + secondary_blocks, block = warp_size * warps;
    int per_sm = 0;
    gpuErrchk(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &per_sm, rfm_set_trace, block, 0));
    if ((uint64_t)per_sm * sm_count_ < grid)
      throw std::runtime_error("rfm_set: blocks cannot all be resident at once");
    if (n)
      gpuErrchk(cudaMemcpy(d_offsets_, offsets.data(), n * sizeof(uint64_t),
                           cudaMemcpyHostToDevice));
    gpuErrchk(cudaMemset(d_control_, 0, sizeof(Control)));
    gpuErrchk(cudaMemset(d_sm_, 0xff, sm_slots_ * sizeof(uint32_t)));
    gpuErrchk(cudaMemset(d_timing_, 0, 2 * sizeof(unsigned long long)));
    rfm_set_trace<<<grid, block>>>(
        reinterpret_cast<volatile uint32_t *>(layout_ + primary_offset), layout_,
        d_offsets_, n, samples_, max_loads_, d_control_, d_latency_, d_sm_, d_timing_);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());
    Result result;
    unsigned long long timing[2];
    gpuErrchk(cudaMemcpy(timing, d_timing_, sizeof(timing), cudaMemcpyDeviceToHost));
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
    result.barrier_ok = control.barrier_timeout == 0;
    result.observer_sm = sm[0];
    result.secondary_blocks = secondary_blocks;
    for (unsigned b = 1; b <= secondary_blocks; ++b)
      result.secondary_blocks_on_observer_sm += sm[b] == sm[0];
    return result;
  }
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
  unsigned shift_percent = 200;  // median >= this % of the baseline median also triggers; 0 = off
  bool reduce = true;
  bool control = true;
  uint64_t seed = 42;
  long primary_row = -1;  // index into the eligible rows; -1 = middle
  unsigned pause_ms = 0;
  size_t min_group = 8;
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
//                        cross the spike threshold (default 200; 0 disables)
// RFM_SET_REDUCE         1 = reduce a triggering full set to a minimal one (default 1)
// RFM_SET_CONTROL        1 = also run N rows of a different bank as a control (default 1)
// RFM_SET_SEED           shuffle seed for row choice and trial order (default 42)
// RFM_SET_PRIMARY_ROW    index among the eligible rows used as primary (default: middle)
// RFM_SET_MAX_LOADS      per-secondary load cap if the observer never finishes
// RFM_SET_PAUSE_MS       idle gap after every trial (default 0)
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
  config.shift_percent = env_number("RFM_SET_SHIFT_PERCENT", 200, 0, 100000);
  config.reduce = env_number("RFM_SET_REDUCE", 1, 0, 1);
  config.control = env_number("RFM_SET_CONTROL", 1, 0, 1);
  config.seed = env_number("RFM_SET_SEED", 42, 0, ~0ull);
  config.pause_ms = env_number("RFM_SET_PAUSE_MS", 0, 0, 600000);
  uint64_t primary = env_number("RFM_SET_PRIMARY_ROW", ~0ull, 0, ~0ull);
  if (primary != ~0ull) config.primary_row = (long)primary;
  if (config.min_spikes > config.samples)
    throw std::invalid_argument("RFM_SET_MIN_SPIKES exceeds RFM_SET_SAMPLES");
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

inline std::vector<size_t> eligible_rows(const Groups &groups, size_t min_group) {
  std::vector<size_t> rows;
  for (size_t i = 0; i < groups.size(); ++i)
    if (groups[i].size() >= min_group) rows.push_back(i);
  return rows;
}

template <typename T>
inline std::string join(const std::vector<T> &values, char separator = ';') {
  std::ostringstream out;
  for (size_t i = 0; i < values.size(); ++i) out << (i ? std::string(1, separator) : "") << values[i];
  return out.str();
}

struct Trial {
  std::string series;  // baseline, same_bank, other_bank, reduced
  unsigned n, repeat;
  Result result;
  std::string run_directory;
};

inline std::string run_name(const std::string &series, unsigned n, unsigned repeat) {
  char buffer[96];
  std::snprintf(buffer, sizeof(buffer), "%s_n%04u_rep%02u", series.c_str(), n, repeat);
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
}

// Returns true if the full set triggered RFM-like spikes.
inline bool run_bank(const BankRows &bank, const BankRows *other, uint8_t *layout,
                     const fs::path &directory, const Config &config) {
  fs::create_directories(directory / "runs");
  auto eligible = eligible_rows(bank.groups, config.min_group);
  std::cout << "rfm_set reference=" << bank.prefix << " eligible_rows=" << eligible.size()
            << std::endl;
  if (eligible.size() < 2) {
    std::cout << "rfm_set reference=" << bank.prefix
              << " skipped: needs at least 2 rows with >= " << config.min_group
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
    for (size_t row : eligible_rows(other->groups, config.min_group)) control_pool.push_back(row);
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
  auto launch = [&](const std::vector<uint64_t> &offsets) {
    Result result = probe.run(primary_offset, offsets);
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
    if (!result.barrier_ok) return false;
    Stats s = stats(result.latency, threshold);
    bool spiky = s.spikes >= config.min_spikes;
    bool shifted = config.shift_percent &&
                   (uint64_t)s.median * 100 >= (uint64_t)baseline_median * config.shift_percent;
    return spiky || shifted;
  };
  auto majority = [&](unsigned votes) { return votes * 2 > config.repeats; };

  auto trial_csv = open_output(directory / "trials.csv");
  trial_csv << "series,n,repeat,spikes,median,p99,max,secondary_loads,observer_sm,"
               "secondary_blocks,secondary_blocks_on_observer_sm,barrier_ok,triggered,"
               "sm_mhz,run\n";
  auto write_trial = [&](const Trial &trial) {
    Stats s = stats(trial.result.latency, threshold);
    trial_csv << trial.series << ',' << trial.n << ',' << trial.repeat << ',' << s.spikes
              << ',' << s.median << ',' << s.p99 << ',' << s.max << ','
              << trial.result.secondary_loads << ',' << trial.result.observer_sm << ','
              << trial.result.secondary_blocks << ','
              << trial.result.secondary_blocks_on_observer_sm << ','
              << trial.result.barrier_ok << ',' << is_trigger(trial.result) << ','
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
         << "\nthreshold_source=" << (config.threshold ? "user" : "auto") << "\nseed="
         << config.seed << "\ncontrol_bank=" << (control_offsets.empty() ? "none" : other->prefix)
         << "\ntrigger_rule=(spikes>=min_spikes OR median>=shift_percent% of baseline "
            "median) in a strict majority of repeats\n"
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
      test.votes += is_trigger(result);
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
    confirm_votes += is_trigger(trial.result);
    confirm_spikes.push_back(stats(trial.result.latency, threshold).spikes);
  }
  auto minimal = open_output(directory / "minimal_set.csv");
  minimal << "member,group_row,offset,votes_without,repeats,needed\n";
  unsigned needed_count = 0;
  for (size_t i = 0; i < reduced.size(); ++i) {
    std::vector<size_t> without;
    for (size_t j = 0; j < reduced.size(); ++j)
      if (j != i) without.push_back(reduced[j]);
    unsigned votes = 0;
    if (!without.empty()) {
      auto offsets = subset(without);
      for (unsigned repeat = 0; repeat < confirm; ++repeat)
        votes += is_trigger(launch(offsets));
    }
    bool needed = without.empty() || votes * 2 <= confirm;
    needed_count += needed;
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
              << "RFM_SET_MIN_SPIKES / RFM_SET_SHIFT_PERCENT)"
              << std::endl;
  return true;
}

inline void run_all(const std::vector<BankRows> &banks, uint8_t *layout,
                    const fs::path &output, const Config &config) {
  for (size_t i = 0; i < banks.size(); ++i) {
    const BankRows *other = banks.size() > 1 ? &banks[(i + 1) % banks.size()] : nullptr;
    run_bank(banks[i], other, layout, output / ("rfm_set_" + banks[i].prefix), config);
  }
}

}  // namespace rfm_set
