/*
 * Precise per-round timing for the delay sweep (sync_delay companion).
 *
 * Differences from sync_delay:
 *  - the same kernel body is timed with clock64 (SM cycles) AND %globaltimer
 *    (wall-clock ns) in the same launch, so the real SM clock during the run is
 *    measured instead of assuming deviceProp.clockRate (max boost clock);
 *  - each delay value is measured REPEATS times after one discarded warm-up
 *    launch, so run-to-run spread is visible;
 *  - one CSV row per launch; nothing is averaged away.
 *
 * period = 0 skips the memory access and times the add loop alone, which
 * calibrates the cost of one inserted addition.
 */
#include <rh_impls.cuh>
#include <rh_utils.cuh>

#include <fstream>
#include <iostream>
#include <numeric>
#include <stdint.h>
#include <vector>

std::string CLI_PREFIX = "(sync_precise): ";

__device__ __forceinline__ uint64_t
globaltimer_ns ()
{
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

/* Same hammering body as warp_simple_hammer_kernel. */
__global__ void
precise_hammer_kernel (uint8_t **addr_arr, uint64_t count, uint64_t n,
                       uint64_t k, uint64_t len, uint64_t delay,
                       uint64_t period, uint64_t *out)
{
  uint64_t ret = 0, temp = 1, cs = 0, ce = 0, gs = 0, ge = 0;
  uint64_t warpId = threadIdx.x / 32;
  uint64_t lane = threadIdx.x % 32;

  if (warpId < n && lane < k && lane + warpId * k < len)
    {
      uint8_t *addr = *(addr_arr + lane + warpId * k);
      asm volatile("{\n\t"
                   "discard.global.L2 [%0], 128;\n\t"
                   "}" ::"l"(addr));

      if (threadIdx.x == 0)
        {
          gs = globaltimer_ns ();
          cs = clock64 ();
        }
      __syncthreads ();
      for (; count--;)
        {
          for (uint64_t i = period; i--;)
            {
              asm volatile("{\n\t"
                           "discard.global.L2 [%1], 128;\n\t"
                           "ld.u8.global.volatile %0, [%1];\n\t"
                           "}"
                           : "=l"(temp)
                           : "l"(addr));
              __threadfence_block ();
            }
          for (uint64_t i = delay; i--;)
            ret += temp;
        }
      __syncthreads ();
      if (threadIdx.x == 0)
        {
          ce = clock64 ();
          ge = globaltimer_ns ();
          out[0] = ce - cs;
          out[1] = ge - gs;
          out[2] = ret;
        }
      __syncthreads ();
    }
}

int
main (int argc, char *argv[])
{
  if (argc != 15)
    {
      std::cerr << "usage: sync_delay_precise ROWSET NUM_VICTIM STEP ITER ROWID "
                   "SIZE CSV N_WARPS K_THREADS PERIOD MIN_DELAY MAX_DELAY "
                   "NUM_ROWS REPEATS\n";
      return 2;
    }
  const uint64_t num_victim = std::stoull (argv[2]);
  const uint64_t step = std::stoull (argv[3]);
  const uint64_t it = std::stoull (argv[4]);
  const uint64_t rowId = std::stoull (argv[5]);
  const uint64_t size = std::stoull (argv[6]);
  std::ofstream csv (argv[7]);
  const uint64_t n = std::stoull (argv[8]);
  const uint64_t k = std::stoull (argv[9]);
  const uint64_t period = std::stoull (argv[10]);
  const uint64_t min_delay = std::stoull (argv[11]);
  const uint64_t max_delay = std::stoull (argv[12]);
  const uint64_t num_rows = std::stoull (argv[13]);
  const uint64_t repeats = std::stoull (argv[14]);

  uint8_t *layout;
  cudaMalloc (&layout, size);
  std::ifstream row_set_file (argv[1]);
  RowList rows = read_row_from_file (row_set_file, layout);
  row_set_file.close ();
  if ((int64_t)(rows.size () - 2 * num_victim - 1) < 0)
    {
      std::cerr << "Not enough rows for the requested victims\n";
      return 1;
    }

  std::vector<uint64_t> all_vics (num_rows);
  std::iota (all_vics.begin (), all_vics.end (), 0);
  set_rows (rows, all_vics, MEM_PAT::VICTIM_PAT, step);
  start_simple_hammer (rows, all_vics, 1);

  cudaDeviceProp prop;
  cudaGetDeviceProperties (&prop, 0);
  csv << "# max_clock_hz=" << prop.clockRate * 1000.0 << " iterations=" << it
      << " warps=" << n << " threads=" << k << " period=" << period << "\n";
  csv << "delay,repeat,cycles,globaltimer_ns,cycles_per_round,"
         "ns_per_round_globaltimer,effective_clock_ghz\n";

  uint64_t *out_dev;
  cudaMalloc (&out_dev, 3 * sizeof (uint64_t));

  for (uint64_t d = min_delay; d < max_delay; d++)
    {
      auto victims = get_sequential_victims (rows, rowId, num_victim + 2, 4);
      auto aggressors = get_aggressors (rows, rowId, num_victim + 1, 4);
      set_rows (rows, victims, MEM_PAT::VICTIM_PAT, step);
      set_rows (rows, aggressors, MEM_PAT::AGGRES_PAT, step);
      evict_L2cache (layout);
      clear_L2cache_rows (rows, victims, step);
      start_simple_hammer (rows, victims, 1);

      std::vector<uint8_t *> agg_host;
      for (auto a : aggressors)
        agg_host.push_back (rows[a][0]);
      uint8_t **agg_dev;
      cudaMalloc (&agg_dev, sizeof (uint8_t *) * agg_host.size ());
      cudaMemcpy (agg_dev, agg_host.data (),
                  sizeof (uint8_t *) * agg_host.size (),
                  cudaMemcpyHostToDevice);
      for (uint64_t r = 0; r <= repeats; r++)
        {
          precise_hammer_kernel<<<1, 1024>>> (agg_dev, it, n, k,
                                              aggressors.size (), d, period,
                                              out_dev);
          cudaDeviceSynchronize ();
          uint64_t out[3];
          cudaMemcpy (out, out_dev, sizeof (out), cudaMemcpyDeviceToHost);
          /* r == 0 is the first launch after setup, the one sync_delay
             measures; it is kept (repeat column 0) so the two methods can be
             compared. The analyzer skips it unless --include-first is given. */
          csv << d << ',' << r << ',' << out[0] << ',' << out[1] << ','
              << (double)out[0] / it << ',' << (double)out[1] / it << ','
              << (double)out[0] / out[1] << '\n';
        }
      cudaFree (agg_dev);
      csv.flush ();
      std::cout << CLI_PREFIX << "delay " << d << " done\n";
    }
  cudaFree (out_dev);
  return 0;
}
