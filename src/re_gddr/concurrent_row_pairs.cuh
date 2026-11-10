#pragma once

#include <numeric>
#include <random>

namespace concurrent_pairs {
struct Sample {
  uint64_t start_ns, end_ns, cycles;
};

struct Trial {
  uint64_t begin_ns, probe_end_ns, pressure_begin_ns, pressure_end_ns;
  uint64_t pressure_loads;
  unsigned observed, timed_out;
};

__device__ uint64_t timer() {
  uint64_t result;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(result) :: "memory");
  return result;
}

__device__ uint64_t load(uint8_t *address, uint32_t &sum) {
  uint64_t begin, end;
  asm volatile(
      "{ .reg .u32 value;\n\t"
      "discard.global.L2 [%3], 128;\n\t"
      "mov.u64 %0, %%clock64;\n\t"
      "ld.volatile.global.u32 value, [%3];\n\t"
      "add.u32 %2, %2, value;\n\t"
      "mov.u64 %1, %%clock64;\n\t"
      "}" : "=&l"(begin), "=l"(end), "+r"(sum) : "l"(address) : "memory");
  return end - begin;
}

// Two resident warps avoid a cross-block spin barrier and scheduling deadlock.
__global__ void trace(uint8_t *a, uint8_t *b, bool active, unsigned count,
                      Sample *samples, uint32_t *checksums) {
  uint32_t sum = 0;
  for (unsigned i = 0; i < count; ++i) {
    __syncthreads();
    if (threadIdx.x == 0) {
      uint64_t begin = timer();
      uint64_t cycles = load(a, sum);
      samples[i] = {begin, timer(), cycles};
    } else if (threadIdx.x == 32 && active) {
      load(b, sum);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0 || threadIdx.x == 32)
    checksums[threadIdx.x / 32] = sum;
}

// Co-resident warps run independently; only the trial boundaries synchronize.
__global__ void sustained_trace(uint8_t *a, uint8_t *b, bool active,
                                unsigned count, uint64_t max_ns,
                                Sample *samples, Trial *trial,
                                uint32_t *checksums) {
  __shared__ int done, started;
  __shared__ uint64_t begin;
  if (threadIdx.x == 0) {
    done = started = 0;
    begin = timer();
  }
  __syncthreads();
  uint32_t sum = 0;
  if (threadIdx.x == 32) {
    uint64_t pressure_begin = timer(), loads = 0;
    atomicExch(&started, 1);
    while (atomicAdd(&done, 0) == 0 && timer() - begin < max_ns) {
      if (active) {
        load(b, sum);
        ++loads;
      } else {
        __nanosleep(128);
      }
    }
    trial->pressure_begin_ns = pressure_begin;
    trial->pressure_end_ns = timer();
    trial->pressure_loads = loads;
  } else if (threadIdx.x == 0) {
    while (atomicAdd(&started, 0) == 0 && timer() - begin < max_ns) {}
    unsigned observed = 0;
    for (; observed < count && timer() - begin < max_ns; ++observed) {
      uint64_t start = timer();
      uint64_t cycles = load(a, sum);
      samples[observed] = {start, timer(), cycles};
    }
    uint64_t end = timer();
    atomicExch(&done, 1);
    trial->begin_ns = begin;
    trial->probe_end_ns = end;
    trial->observed = observed;
    trial->timed_out = observed < count || end - begin >= max_ns;
  }
  __syncthreads();
  if (threadIdx.x == 0 || threadIdx.x == 32)
    checksums[threadIdx.x / 32] = sum;
}

// Exact RFM_leakage.cu<<<2,1>>> kernel structure executed on the live mapped allocation.
__global__ void rfm_leakage_trace(volatile uint32_t *base_address,
                                  volatile uint32_t *secondary_address,
                                  bool active, unsigned count,
                                  Sample *samples, uint32_t *checksums) {
  if (blockIdx.x == 0) {
    uint32_t start, end;
    uint32_t temp = 0;
    uint32_t dummy_sum_receiver = 0;
    #pragma unroll 1
    for (unsigned loop_var = 0; loop_var < count; ++loop_var) {
      uint64_t begin_ns = timer();
      asm volatile("mov.u32 %0, %%clock;" : "=r"(start));
      asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(temp) : "l"(base_address));
      dummy_sum_receiver += temp;
      asm volatile("mov.u32 %0, %%clock;" : "=r"(end));
      uint64_t end_ns = timer();
      samples[loop_var] = {begin_ns, end_ns, (uint64_t)(uint32_t)(end - start)};
      asm volatile("discard.global.L2 [%0], 128;" : "+l"(base_address));
    }
    checksums[0] = dummy_sum_receiver;
  } else if (active) {
    uint32_t temp = 0;
    for (unsigned k = 0; k < count; ++k) {
      asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(temp) : "l"(secondary_address));
      asm volatile("discard.global.L2 [%0], 128;" : "+l"(secondary_address));
    }
    checksums[1] = temp;
  }
}

struct Job {
  size_t a, b;
  unsigned mode, repeat;
};

inline void run(uint8_t *layout,
                const std::vector<std::vector<uint64_t>> &groups,
                uint64_t step, unsigned row_count, unsigned samples,
                unsigned repeats, const fs::path &directory,
                uint64_t max_trial_ns = 0) {
  if (step != 256)
    throw std::invalid_argument("concurrent pairs require step=256");
  std::vector<size_t> eligible;
  for (size_t i = 0; i < groups.size(); ++i)
    if (groups[i].size() == 8) eligible.push_back(i);
  if (eligible.size() < row_count)
    throw std::runtime_error("not enough exact-eight candidate rows for concurrent pairs");
  std::vector<size_t> selected;
  for (unsigned i = 0; i < row_count; ++i)
    selected.push_back(eligible[i * (eligible.size() - 1) / (row_count - 1)]);
  fs::create_directory(directory);
  auto rows = open_output(directory / "selected_rows.csv");
  rows << "row,member,offset\n";
  for (size_t row : selected)
    for (size_t m = 0; m < groups[row].size(); ++m)
      rows << row << ',' << m << ',' << groups[row][m] << '\n';
  bool rfm_mode = max_trial_ns == 1;
  bool sustained_mode = max_trial_ns >= 100000;
  auto meta = open_output(directory / "protocol.txt");
  meta << "protocol=" << (rfm_mode ? "rfm_leakage_two_blocks"
                        : (sustained_mode ? "two_warps_one_block_sustained"
                                          : "two_warps_one_block_barrier_per_pair"))
       << "\nmax_trial_ns=" << (sustained_mode ? max_trial_ns : 0) << '\n'
       << "samples=" << samples << "\nrepeats=" << repeats
       << "\nrows=" << row_count << '\n'
       << "placement=same_live_mapping_allocation\n"
       << "counts=requested_loads_not_ACTs\n"
       << "groups=candidate_rows_not_verified_subbanks\nseed=42\n"
       << "stressor=repeated_single_address_not_forced_row_switches\n"
       << "history=uncontrolled_between_jobs\n";
  std::vector<Job> jobs;
  std::mt19937 rng(42);
  for (unsigned r = 0; r < repeats; ++r) {
    std::vector<Job> batch;
    for (size_t a : selected) {
      batch.push_back({a, a, 0, r});
      if (!rfm_mode) batch.push_back({a, a, 1, r});
      for (size_t b : selected)
        if (a != b) batch.push_back({a, b, 2, r});
    }
    std::shuffle(batch.begin(), batch.end(), rng);
    jobs.insert(jobs.end(), batch.begin(), batch.end());
  }
  Sample *device_samples;
  uint32_t *checksums;
  gpuErrchk(cudaMalloc(&device_samples, samples * sizeof(Sample)));
  gpuErrchk(cudaMalloc(&checksums, 2 * sizeof(uint32_t)));
  Trial *device_trial = nullptr;
  if (sustained_mode) gpuErrchk(cudaMalloc(&device_trial, sizeof(Trial)));
  std::vector<Sample> host(samples);
  auto output = open_output(directory / "samples.csv");
  output << "job,repeat,mode,row_a,row_b,sample,start_ns,end_ns,load_cycles\n";
  auto trials = open_output(directory / "trials.csv");
  trials << "job,repeat,mode,row_a,row_b,requested_samples,observed_samples,"
            "begin_ns,probe_end_ns,pressure_begin_ns,pressure_end_ns,"
            "pressure_loads,timed_out\n";
  const char *names[] = {"probe_only", "same_row", "different_row"};
  for (size_t id = 0; id < jobs.size(); ++id) {
    const auto &job = jobs[id];
    uint64_t b = job.mode == 1 ? groups[job.a][1] : groups[job.b][0];
    if (rfm_mode)
      rfm_leakage_trace<<<2, 1>>>(
          reinterpret_cast<volatile uint32_t *>(layout + groups[job.a][0]),
          reinterpret_cast<volatile uint32_t *>(layout + b),
          job.mode != 0, samples, device_samples, checksums);
    else if (sustained_mode)
      sustained_trace<<<1, 64>>>(layout + groups[job.a][0], layout + b,
                                 job.mode != 0, samples, max_trial_ns,
                                 device_samples, device_trial, checksums);
    else
      trace<<<1, 64>>>(layout + groups[job.a][0], layout + b, job.mode != 0,
                       samples, device_samples, checksums);
    gpuErrchk(cudaGetLastError());
    gpuErrchk(cudaDeviceSynchronize());
    Trial trial{};
    unsigned observed = samples;
    if (sustained_mode) {
      gpuErrchk(cudaMemcpy(&trial, device_trial, sizeof(Trial), cudaMemcpyDeviceToHost));
      observed = trial.observed;
      trials << id << ',' << job.repeat << ',' << names[job.mode] << ','
             << job.a << ',' << job.b << ',' << samples << ',' << observed
             << ',' << trial.begin_ns << ',' << trial.probe_end_ns << ','
             << trial.pressure_begin_ns << ',' << trial.pressure_end_ns << ','
             << trial.pressure_loads << ',' << trial.timed_out << '\n';
      trials.flush();
    }
    gpuErrchk(cudaMemcpy(host.data(), device_samples, observed * sizeof(Sample),
                         cudaMemcpyDeviceToHost));
    for (unsigned i = 0; i < observed; ++i)
      output << id << ',' << job.repeat << ',' << names[job.mode] << ','
             << job.a << ',' << job.b << ',' << i << ',' << host[i].start_ns
             << ',' << host[i].end_ns << ',' << host[i].cycles << '\n';
    output.flush();
    if (sustained_mode && (trial.timed_out || (job.mode != 0 && !trial.pressure_loads)))
      throw std::runtime_error(
          "sustained trial timed out or had no pressure; raw data preserved, "
          "do not classify this incomplete run");
  }
  if (device_trial) gpuErrchk(cudaFree(device_trial));
  gpuErrchk(cudaFree(checksums));
  gpuErrchk(cudaFree(device_samples));
}
} // namespace concurrent_pairs
