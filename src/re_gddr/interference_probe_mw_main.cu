#include <rh_utils.cuh>

#include <cuda/atomic>

#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

/*
 * interference_probe_mw: multi-warp variant of interference_probe.
 *
 * The original single-thread executable (interference_probe_main.cu) is left
 * untouched and remains the baseline experiment. This executable keeps the
 * same address selection (num_agg consecutive row-set rows for aggressors,
 * one separate row for the probe) and the same discard.global.L2 + ld.volatile
 * access idiom, but runs the aggressor accesses CONCURRENTLY with the probe:
 *
 *   block of 32 * (agg_warps + 1) threads
 *     warps 0 .. agg_warps-1 : aggressor warps (first threads_per_warp lanes
 *                              of each are active)
 *     warp  agg_warps        : dedicated probe warp (lane 0 takes the timed
 *                              probe access)
 *
 * Synchronization design:
 *   - One __syncthreads() at kernel entry, reached by every thread, used only
 *     as a start gate. There are no barriers afterwards, so nothing can stall
 *     the aggressors while the probe is measuring.
 *   - Stop signalling uses a device-scope cuda::atomic_ref with release
 *     store / acquire load. Plain volatile is not relied on.
 *   - The probe warp sets the stop flag on EVERY exit path (detection plus
 *     confirmation rounds, max_rounds reached, or deadline). Aggressor
 *     threads also carry their own clock64 watchdog, so they terminate even
 *     if the probe warp never sets the flag.
 *
 * Access counting: each aggressor thread publishes its cumulative issued
 * access count with a relaxed atomic store after each burst. The probe warp
 * sums the counters after each timed probe. The sum is "aggressor
 * discard+reload accesses issued", lagging by at most
 * agg_warps * threads_per_warp * burst_size; it is NOT an exact DRAM
 * activation count.
 *
 * burst_size == 0 is the pressure-free control for this launch geometry:
 * identical block shape and probe warp, but aggressor threads issue no memory
 * accesses (they __nanosleep between stop-flag polls).
 */

std::string CLI_PREFIX = "(interference-probe-mw): ";

namespace
{

using u32_ref = cuda::atomic_ref<uint32_t, cuda::thread_scope_device>;
using u64_ref = cuda::atomic_ref<uint64_t, cuda::thread_scope_device>;

enum Termination : uint32_t
{
  TERM_MAX_ROUNDS = 0,
  TERM_DETECTED = 1,
  TERM_DEADLINE = 2
};

uint64_t
parse_number (const char *text, const char *name)
{
  std::string input (text);
  uint64_t value = 0;
  auto result = std::from_chars (input.data (), input.data () + input.size (),
                                 value);
  if (result.ec != std::errc () || result.ptr != input.data () + input.size ())
    throw std::invalid_argument (std::string ("invalid ") + name + ": " + input);
  return value;
}

} // namespace

__global__ void
interference_probe_mw_kernel (
   uint8_t **agg_arr, uint64_t num_agg, uint8_t *probe_addr,
   uint32_t agg_warps, uint32_t threads_per_warp, uint64_t burst_size,
   uint64_t max_rounds, uint64_t confirm_rounds, uint64_t threshold_clk,
   uint64_t probe_interval_clk, uint64_t probe_jitter_clk,
   uint64_t deadline_clk, uint32_t *stop_flag,
   uint64_t *agg_counters, uint64_t *probe_start_arr, uint64_t *probe_lat_arr,
   uint64_t *agg_snapshot_arr, uint64_t *rounds_completed_out,
   uint64_t *detected_round_out, uint32_t *termination_out)
{
  const uint32_t warp = threadIdx.x / 32;
  const uint32_t lane = threadIdx.x % 32;
  const bool is_probe_warp = (warp == agg_warps);
  const bool is_agg_thread = (warp < agg_warps && lane < threads_per_warp);

  /* Start gate: the only barrier. Every thread of the block reaches it. */
  __syncthreads ();
  const uint64_t t0 = clock64 ();

  if (is_agg_thread)
    {
      const uint64_t g = (uint64_t)warp * threads_per_warp + lane;
      u32_ref stop (*stop_flag);
      u64_ref my_counter (agg_counters[g]);
      /* Slightly longer than the probe warp's deadline so the probe warp
       * normally reports the timeout itself. */
      const uint64_t agg_deadline_clk = deadline_clk + deadline_clk / 8;
      uint64_t temp __attribute__ ((unused));
      uint64_t issued = 0;

      while (!stop.load (cuda::memory_order_acquire))
       {
         if (clock64 () - t0 > agg_deadline_clk)
           break;

         if (burst_size == 0)
           {
             __nanosleep (2000);
             continue;
           }

         for (uint64_t h = 0; h < burst_size; h++)
           {
             uint8_t *a = agg_arr[(g + issued + h) % num_agg];
             asm volatile ("{\n\t"
                           "discard.global.L2 [%1], 128;\n\t"
                           "ld.u8.global.volatile %0, [%1];\n\t"
                           "}"
                           : "=l" (temp)
                           : "l" (a));
             __threadfence_block ();
           }
         issued += burst_size;
         my_counter.store (issued, cuda::memory_order_relaxed);
       }
    }
  else if (is_probe_warp)
    {
      const uint32_t full = 0xffffffffu;
      const uint64_t n_counters = (uint64_t)agg_warps * threads_per_warp;
      uint64_t detected_round = UINT64_MAX;
      uint64_t stop_round = max_rounds;
      uint32_t deadline_hit = 0;
      uint64_t round = 0;
      uint64_t ps = 0, pe = 0;
      uint64_t temp __attribute__ ((unused));

      for (;;)
       {
         int cont = 1;
         if (lane == 0)
           {
             cont = (round < max_rounds && round < stop_round);
             if (cont && clock64 () - t0 > deadline_clk)
               {
                 cont = 0;
                 deadline_hit = 1;
               }
             uint64_t wait_clk = probe_interval_clk;
             if (probe_jitter_clk > 0)
               {
                 /* splitmix64 of the round index: deterministic, uneven
                    sampling that breaks aliasing with periodic effects. */
                 uint64_t z = round * 0x9E3779B97F4A7C15ULL + 0x1234567ULL;
                 z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
                 z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
                 z ^= z >> 31;
                 wait_clk += z % (probe_jitter_clk + 1);
               }
             if (cont && wait_clk > 0)
               {
                 uint64_t s = clock64 ();
                 while (clock64 () - s < wait_clk)
                   ;
               }
           }
         cont = __shfl_sync (full, cont, 0);
         if (!cont)
           break;

         __syncwarp ();
         if (lane == 0)
           {
             asm volatile ("{\n\t"
                           "discard.global.L2 [%0], 128;\n\t"
                           "}" ::"l" (probe_addr));
             ps = clock64 ();
             asm volatile ("{\n\t"
                           "ld.u8.global.volatile %0, [%1];\n\t"
                           "}"
                           : "=l" (temp)
                           : "l" (probe_addr));
             pe = clock64 ();
           }
         __syncwarp ();

         /* Counter snapshot, outside the timed window. */
         uint64_t part = 0;
         for (uint64_t i = lane; i < n_counters; i += 32)
           part += u64_ref (agg_counters[i]).load (cuda::memory_order_relaxed);
         for (int off = 16; off > 0; off >>= 1)
           part += __shfl_down_sync (full, part, off);

         if (lane == 0)
           {
             probe_start_arr[round] = ps - t0;
             probe_lat_arr[round] = pe - ps;
             agg_snapshot_arr[round] = part;

             if (detected_round == UINT64_MAX && (pe - ps) >= threshold_clk)
               {
                 detected_round = round;
                 uint64_t candidate = round + 1 + confirm_rounds;
                 stop_round = candidate < max_rounds ? candidate : max_rounds;
               }
             round++;
           }
       }

      if (lane == 0)
       {
         *rounds_completed_out = round;
         *detected_round_out = detected_round;
         *termination_out
            = deadline_hit ? TERM_DEADLINE
                           : (detected_round != UINT64_MAX ? TERM_DETECTED
                                                           : TERM_MAX_ROUNDS);
         u32_ref (*stop_flag).store (1, cuda::memory_order_release);
       }
    }
  /* All other lanes fall through and exit; no barriers follow the start gate. */
}

namespace
{

struct DeviceBuffers
{
  uint32_t *stop_flag = nullptr;
  uint64_t *agg_counters = nullptr;
  uint64_t *probe_start = nullptr;
  uint64_t *probe_lat = nullptr;
  uint64_t *agg_snapshot = nullptr;
  uint64_t *rounds_completed = nullptr;
  uint64_t *detected_round = nullptr;
  uint32_t *termination = nullptr;

  DeviceBuffers (uint64_t max_rounds, uint64_t n_counters)
  {
    gpuErrchk (cudaMalloc (&stop_flag, sizeof (uint32_t)));
    gpuErrchk (cudaMalloc (&agg_counters, sizeof (uint64_t) * n_counters));
    gpuErrchk (cudaMalloc (&probe_start, sizeof (uint64_t) * max_rounds));
    gpuErrchk (cudaMalloc (&probe_lat, sizeof (uint64_t) * max_rounds));
    gpuErrchk (cudaMalloc (&agg_snapshot, sizeof (uint64_t) * max_rounds));
    gpuErrchk (cudaMalloc (&rounds_completed, sizeof (uint64_t)));
    gpuErrchk (cudaMalloc (&detected_round, sizeof (uint64_t)));
    gpuErrchk (cudaMalloc (&termination, sizeof (uint32_t)));
    gpuErrchk (cudaMemset (agg_counters, 0, sizeof (uint64_t) * n_counters));
    gpuErrchk (cudaMemset (stop_flag, 0, sizeof (uint32_t)));
  }

  ~DeviceBuffers ()
  {
    cudaFree (stop_flag);
    cudaFree (agg_counters);
    cudaFree (probe_start);
    cudaFree (probe_lat);
    cudaFree (agg_snapshot);
    cudaFree (rounds_completed);
    cudaFree (detected_round);
    cudaFree (termination);
  }
};

} // namespace

int
main (int argc, char *argv[])
{
  if (argc < 17 || argc > 20)
    {
      std::cerr << CLI_PREFIX
               << "usage: interference_probe_mw <row_set_file> <mem_size> "
                  "<agg_row_id> <num_agg> <probe_row_id> <agg_warps> "
                  "<threads_per_warp> <burst_size> <max_rounds> "
                  "<confirm_rounds> <warmup_rounds> "
                  "<threshold_ns, negative = no on-device detection> <step> "
                  "<probe_interval_ns> <deadline_ms> <output_samples_csv> "
                  "[agg_mode: 0=distinct rows (default), 1=same-row control, "
                  "2=distinct rows shifted by agg_shift bytes] "
                  "[agg_shift, default 256] [probe_jitter_ns, default 0]\n";
      return 1;
    }

  std::string row_set_path = argv[1];
  uint64_t mem_size = parse_number (argv[2], "mem_size");
  uint64_t agg_row_id = parse_number (argv[3], "agg_row_id");
  uint64_t num_agg = parse_number (argv[4], "num_agg");
  uint64_t probe_row_id = parse_number (argv[5], "probe_row_id");
  uint64_t agg_warps = parse_number (argv[6], "agg_warps");
  uint64_t threads_per_warp = parse_number (argv[7], "threads_per_warp");
  uint64_t burst_size = parse_number (argv[8], "burst_size");
  uint64_t max_rounds = parse_number (argv[9], "max_rounds");
  uint64_t confirm_rounds = parse_number (argv[10], "confirm_rounds");
  uint64_t warmup_rounds = parse_number (argv[11], "warmup_rounds");
  double threshold_ns = std::stod (argv[12]);
  uint64_t step = parse_number (argv[13], "step");
  uint64_t probe_interval_ns = parse_number (argv[14], "probe_interval_ns");
  uint64_t deadline_ms = parse_number (argv[15], "deadline_ms");
  std::string output_path = argv[16];
  uint64_t agg_mode = argc >= 18 ? parse_number (argv[17], "agg_mode") : 0;
  if (agg_mode > 2)
    throw std::invalid_argument ("agg_mode must be 0, 1 or 2");
  uint64_t agg_shift = argc >= 19 ? parse_number (argv[18], "agg_shift") : 256;
  uint64_t probe_jitter_ns
     = argc == 20 ? parse_number (argv[19], "probe_jitter_ns") : 0;

  if (num_agg == 0)
    throw std::invalid_argument ("num_agg must be >= 1");
  if (agg_warps < 1 || agg_warps > 31)
    throw std::invalid_argument ("agg_warps must be in [1, 31]");
  if (threads_per_warp < 1 || threads_per_warp > 32)
    throw std::invalid_argument ("threads_per_warp must be in [1, 32]");
  if (max_rounds == 0)
    throw std::invalid_argument ("max_rounds must be >= 1");

  size_t free_bytes = 0, total_bytes = 0;
  gpuErrchk (cudaMemGetInfo (&free_bytes, &total_bytes));
  if (mem_size > free_bytes)
    throw std::invalid_argument (
       "mem_size exceeds currently free VRAM (" + std::to_string (free_bytes)
       + " bytes free)");

  uint8_t *layout = nullptr;
  gpuErrchk (cudaMalloc (&layout, mem_size));

  std::ifstream row_set_file (row_set_path);
  if (!row_set_file)
    throw std::runtime_error ("cannot open row-set file: " + row_set_path);
  RowList rows = read_row_from_file (row_set_file, layout);
  row_set_file.close ();

  uint64_t max_row_id = agg_row_id + num_agg > probe_row_id
                           ? agg_row_id + num_agg
                           : probe_row_id;
  if (rows.size () <= max_row_id)
    throw std::invalid_argument (
       "row-set file does not have enough rows for the requested "
       "agg_row_id/num_agg/probe_row_id");

  /* Same aggressor/probe selection as interference_probe. */
  std::vector<uint64_t> agg_ids (num_agg);
  for (uint64_t i = 0; i < num_agg; i++)
    agg_ids[i] = agg_row_id + i;
  std::vector<uint64_t> probe_id = { probe_row_id };

  set_rows (rows, agg_ids, MEM_PAT::AGGRES_PAT, step);
  set_rows (rows, probe_id, MEM_PAT::VICTIM_PAT, step);
  evict_L2cache (layout);
  clear_L2cache_rows (rows, agg_ids, step);
  clear_L2cache_rows (rows, probe_id, step);

  uint8_t **agg_device_arr;
  gpuErrchk (cudaMalloc (&agg_device_arr, sizeof (uint8_t *) * num_agg));
  auto agg_host_arr = std::make_unique<uint8_t *[]> (num_agg);
  /* agg_mode 1 (traffic-matched control): all aggressor pointers fall inside
     the single row agg_row_id (cycling its blocks), so volume and bank are
     the same but rows are not re-activated. */
  for (uint64_t i = 0; i < num_agg; i++)
    {
      if (agg_mode == 1)
        {
          auto &blocks = rows[agg_row_id];
          agg_host_arr[i] = blocks[i % blocks.size ()];
        }
      else if (agg_mode == 2)
        /* Same row-set addresses displaced by agg_shift: intended to land in
           a different bank; this is NOT verified here (see README). */
        agg_host_arr[i] = rows[agg_ids[i]][0] + agg_shift;
      else
        agg_host_arr[i] = rows[agg_ids[i]][0];
    }
  gpuErrchk (cudaMemcpy (agg_device_arr, agg_host_arr.get (),
                        sizeof (uint8_t *) * num_agg, cudaMemcpyHostToDevice));
  uint8_t *probe_addr = rows[probe_row_id][0];

  struct cudaDeviceProp device_prop;
  cudaGetDeviceProperties (&device_prop, 0);
  double clock_rate_hz = (double)device_prop.clockRate * 1000.0;
  uint64_t threshold_clk
     = threshold_ns < 0 ? UINT64_MAX
                        : (uint64_t) (threshold_ns * clock_rate_hz / 1.0e9);
  uint64_t probe_interval_clk
     = (uint64_t) ((double)probe_interval_ns * clock_rate_hz / 1.0e9);
  uint64_t probe_jitter_clk
     = (uint64_t) ((double)probe_jitter_ns * clock_rate_hz / 1.0e9);
  uint64_t deadline_clk
     = (uint64_t) ((double)deadline_ms * 1.0e-3 * clock_rate_hz);

  const uint64_t n_counters = agg_warps * threads_per_warp;
  const uint32_t block_threads = 32 * (agg_warps + 1);


  /* Warm-up: identical geometry and kernel, detection disabled. */
  if (warmup_rounds > 0)
    {
      DeviceBuffers warm (warmup_rounds, n_counters);
      interference_probe_mw_kernel<<<1, block_threads>>> (
         agg_device_arr, num_agg, probe_addr, agg_warps, threads_per_warp,
         burst_size, warmup_rounds, 0, UINT64_MAX, probe_interval_clk,
         probe_jitter_clk,
         deadline_clk, warm.stop_flag, warm.agg_counters, warm.probe_start,
         warm.probe_lat, warm.agg_snapshot, warm.rounds_completed,
         warm.detected_round, warm.termination);
      gpuErrchk (cudaGetLastError ());
      gpuErrchk (cudaDeviceSynchronize ());
    }

  std::cerr << CLI_PREFIX << "agg_warps=" << agg_warps
           << " threads_per_warp=" << threads_per_warp
           << " burst_size=" << burst_size << " max_rounds=" << max_rounds
           << " threshold_ns=" << threshold_ns
           << " (threshold_clk=" << threshold_clk << ")\n";

  DeviceBuffers buf (max_rounds, n_counters);
  interference_probe_mw_kernel<<<1, block_threads>>> (
     agg_device_arr, num_agg, probe_addr, agg_warps, threads_per_warp,
     burst_size, max_rounds, confirm_rounds, threshold_clk, probe_interval_clk,
     probe_jitter_clk,
     deadline_clk, buf.stop_flag, buf.agg_counters, buf.probe_start,
     buf.probe_lat, buf.agg_snapshot, buf.rounds_completed, buf.detected_round,
     buf.termination);
  gpuErrchk (cudaGetLastError ());
  gpuErrchk (cudaDeviceSynchronize ());

  uint64_t rounds_completed = 0, detected_round = UINT64_MAX;
  uint32_t termination = 0;
  gpuErrchk (cudaMemcpy (&rounds_completed, buf.rounds_completed,
                        sizeof (uint64_t), cudaMemcpyDeviceToHost));
  gpuErrchk (cudaMemcpy (&detected_round, buf.detected_round,
                        sizeof (uint64_t), cudaMemcpyDeviceToHost));
  gpuErrchk (cudaMemcpy (&termination, buf.termination, sizeof (uint32_t),
                        cudaMemcpyDeviceToHost));

  std::vector<uint64_t> probe_start_host (rounds_completed);
  std::vector<uint64_t> probe_lat_host (rounds_completed);
  std::vector<uint64_t> snapshot_host (rounds_completed);
  std::vector<uint64_t> counters_host (n_counters);
  if (rounds_completed > 0)
    {
      gpuErrchk (cudaMemcpy (probe_start_host.data (), buf.probe_start,
                            sizeof (uint64_t) * rounds_completed,
                            cudaMemcpyDeviceToHost));
      gpuErrchk (cudaMemcpy (probe_lat_host.data (), buf.probe_lat,
                            sizeof (uint64_t) * rounds_completed,
                            cudaMemcpyDeviceToHost));
      gpuErrchk (cudaMemcpy (snapshot_host.data (), buf.agg_snapshot,
                            sizeof (uint64_t) * rounds_completed,
                            cudaMemcpyDeviceToHost));
    }
  gpuErrchk (cudaMemcpy (counters_host.data (), buf.agg_counters,
                        sizeof (uint64_t) * n_counters,
                        cudaMemcpyDeviceToHost));
  uint64_t agg_accesses_total = 0;
  for (uint64_t c : counters_host)
    agg_accesses_total += c;

  std::ofstream out (output_path);
  if (!out)
    throw std::runtime_error ("cannot open output: " + output_path);
  out.exceptions (std::ios::badbit | std::ios::failbit);
  /* The first six columns match interference_probe's samples CSV so the
   * existing plotting code can read both; cumulative_activation_count is
   * aggressor accesses ISSUED here, not exact DRAM ACTs. */
  out << "round,cumulative_activation_count,cumulative_elapsed_ns,"
        "round_elapsed_ns,probe_latency_ns,is_detected_round,probe_start_ns\n";

  uint64_t prev_end_ns = 0;
  std::vector<uint64_t> end_ns (rounds_completed);
  for (uint64_t i = 0; i < rounds_completed; i++)
    {
      end_ns[i] = toNS (probe_start_host[i] + probe_lat_host[i]);
      out << i << ',' << snapshot_host[i] << ',' << end_ns[i] << ','
         << (end_ns[i] - prev_end_ns) << ',' << toNS (probe_lat_host[i]) << ','
         << (i == detected_round ? 1 : 0) << ','
         << toNS (probe_start_host[i]) << '\n';
      prev_end_ns = end_ns[i];
    }
  out.close ();

  const char *term_names[] = { "max_rounds", "detected", "deadline" };
  std::cout << CLI_PREFIX << "mode=multi_warp\n";
  std::cout << CLI_PREFIX << "agg_warps=" << agg_warps << '\n';
  std::cout << CLI_PREFIX << "threads_per_warp=" << threads_per_warp << '\n';
  std::cout << CLI_PREFIX << "rounds_completed=" << rounds_completed << '\n';
  std::cout << CLI_PREFIX << "termination=" << term_names[termination] << '\n';
  std::cout << CLI_PREFIX << "agg_accesses_total=" << agg_accesses_total
           << '\n';
  if (detected_round != UINT64_MAX)
    {
      std::cout << CLI_PREFIX << "detected_round=" << detected_round << '\n';
      std::cout << CLI_PREFIX << "N_eff=" << snapshot_host[detected_round]
               << '\n';
      std::cout << CLI_PREFIX << "W_eff_ns=" << end_ns[detected_round] << '\n';
      std::cout << CLI_PREFIX << "observed_latency_ns="
               << toNS (probe_lat_host[detected_round]) << '\n';
    }
  else
    {
      std::cout << CLI_PREFIX << "detected_round=none\n";
      std::cout << CLI_PREFIX << "N_eff=NA\n";
      std::cout << CLI_PREFIX << "W_eff_ns=NA\n";
      std::cout << CLI_PREFIX << "observed_latency_ns=NA\n";
    }
  std::cout << CLI_PREFIX << "threshold_ns=" << threshold_ns << '\n';

  cudaFree (layout);
  cudaFree (agg_device_arr);
  return 0;
}
