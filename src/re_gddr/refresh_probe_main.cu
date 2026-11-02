#include <rh_utils.cuh>

#include <charconv>
#include <chrono>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>

/*
 * refresh_probe: empirically measures tREFI (and any coarser RFM-like
 * periodicity) by repeatedly re-activating a SINGLE DRAM row from a single
 * GPU thread and recording the latency of EVERY individual access.
 *
 * Every other timing tool in this codebase (ConflictProber::repeat_n_addr_exp,
 * simple_hammer_kernel, etc.) either reduces many samples down to one robust
 * median value, or only reports a single aggregate elapsed time for a whole
 * burst of accesses. Both of those throw away exactly the signal we need
 * here: a REF (or RFM) command briefly stalls the memory controller, so one
 * access out of every ~tREFI/tRC accesses will show an abnormally large
 * latency spike. By keeping every raw sample we can locate those spikes and
 * read off their spacing directly, instead of assuming a datasheet value.
 */

std::string CLI_PREFIX = "(refresh-probe): ";

namespace
{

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

/*
 * Single-thread kernel: repeatedly discard the L2 line for addr and reload
 * it, timing each individual reload with clock64(). This mirrors
 * uncached_access_timing_device() in drama_conflict_prober.cu, except it
 * keeps every sample instead of folding them into a median.
 */
__global__ void
refresh_probe_kernel (uint8_t *addr, uint64_t count, uint64_t *time_arr)
{
  uint64_t temp __attribute__ ((unused));
  uint64_t clock_start, clock_end;

  for (uint64_t i = 0; i < count; i++)
    {
      asm volatile ("{\n\t"
                   "discard.global.L2 [%0], 128;\n\t"
                   "}" ::"l" (addr));

      clock_start = clock64 ();
      asm volatile ("{\n\t"
                   "ld.u8.global.volatile %0, [%1];\n\t"
                   "}"
                   : "=l" (temp)
                   : "l" (addr));
      clock_end = clock64 ();

      time_arr[i] = clock_end - clock_start;
    }
}

int
main (int argc, char *argv[])
{
  if (argc != 6)
    {
      std::cerr << CLI_PREFIX
               << "usage: refresh_probe <size> <offset> <count> "
                  "<output_file> <warmup_iters>\n";
      return 1;
    }

  uint64_t size = parse_number (argv[1], "size");
  uint64_t offset = parse_number (argv[2], "offset");
  uint64_t count = parse_number (argv[3], "count");
  std::string output_path = argv[4];
  uint64_t warmup_iters = parse_number (argv[5], "warmup_iters");

  if (offset >= size)
    throw std::invalid_argument ("offset must be < size");

  uint8_t *layout = nullptr;
  gpuErrchk (cudaMalloc (&layout, size));
  gpuErrchk (cudaMemset (layout, 0, size));

  uint64_t *time_arr_device = nullptr;
  gpuErrchk (cudaMalloc (&time_arr_device, sizeof (uint64_t) * count));

  uint8_t *target = layout + offset;

  /* Warm up the clock (same approach as gen_time_same_main.cu) so the GPU
   * is at a stable clock state before we take the real measurement. */
  for (uint64_t i = 0; i < warmup_iters; i++)
    refresh_probe_kernel<<<1, 1>>> (target, 1, time_arr_device);
  gpuErrchk (cudaGetLastError ());
  gpuErrchk (cudaDeviceSynchronize ());

  std::cerr << CLI_PREFIX << "running " << count
           << " sequential accesses to offset " << offset << " ...\n";

  auto wall_start = std::chrono::steady_clock::now ();
  refresh_probe_kernel<<<1, 1>>> (target, count, time_arr_device);
  gpuErrchk (cudaGetLastError ());
  gpuErrchk (cudaDeviceSynchronize ());
  auto wall_end = std::chrono::steady_clock::now ();

  std::cerr << CLI_PREFIX << "kernel wall time: "
           << std::chrono::duration_cast<std::chrono::milliseconds> (
                  wall_end - wall_start)
                  .count ()
           << " ms\n";

  std::vector<uint64_t> time_arr_host (count);
  gpuErrchk (cudaMemcpy (time_arr_host.data (), time_arr_device,
                         sizeof (uint64_t) * count, cudaMemcpyDeviceToHost));

  std::ofstream out (output_path);
  if (!out)
    throw std::runtime_error ("cannot open output: " + output_path);
  out.exceptions (std::ios::badbit | std::ios::failbit);

  for (uint64_t i = 0; i < count; i++)
    out << toNS (time_arr_host[i]) << '\n';

  cudaFree (layout);
  cudaFree (time_arr_device);

  std::cerr << CLI_PREFIX << "wrote " << count << " samples to "
           << output_path << '\n';
  return 0;
}
