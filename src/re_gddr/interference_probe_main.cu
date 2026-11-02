#include <rh_utils.cuh>

#include <charconv>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

/*
 * interference_probe: estimates the "effective hammering window" on this
 * GPU -- the elapsed time (W_eff) and number of completed row activations
 * (N_eff) before the FIRST statistically-significant latency deviation is
 * observed at a dedicated probe address, while a configurable burst of
 * aggressor-row accesses ("activation pressure") runs in between probe
 * samples.
 *
 * This does not attempt to classify whether a detected deviation is caused
 * by REF, RFM, or something else (scheduling/queueing/clock noise). Every
 * detection is reported as "candidate refresh-related interference" only.
 *
 * Design rationale (see also README "Effective Interference Window"
 * section):
 *   - burst_size == 0 is the "control" / baseline mode: the kernel still
 *     runs through the exact same row-set addressing, pattern-setup and L2
 *     eviction path as burst_size > 0, but performs no aggressor accesses
 *     between probe samples. This keeps every experimental condition
 *     (address pattern, allocation, timing method) identical between the
 *     baseline and the pressure trials, which a separately-addressed tool
 *     (like refresh_probe) cannot guarantee.
 *   - The probe address is a DEDICATED row, distinct from the aggressor
 *     rows, chosen from the same per-bank row-set file (so it experiences
 *     the same bank-level REF/RFM pressure) but far apart in the row-set's
 *     own index order from the aggressor rows. Row-set indices are the
 *     discovery order from same_allocation_map, NOT verified physical row
 *     adjacency -- "far apart in index order" is a best-effort proxy for
 *     "not the same physical row", not a proven physical distance.
 *   - Detection threshold (threshold_ns) is computed OFFLINE from pooled
 *     control-mode samples (median + k * MAD) and passed in here already
 *     converted to raw clock64() ticks, so the on-device hot loop does no
 *     floating point work.
 */

std::string CLI_PREFIX = "(interference-probe): ";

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
 * Single-thread kernel: alternates between a burst of "burst_size" discard
 * + reload accesses to aggressor addresses (the activation-pressure
 * workload) and a single timed discard + reload access to the probe
 * address. Every round records (round-elapsed clock ticks, cumulative
 * activation count, probe-access clock ticks) so the host can reconstruct
 * both an elapsed-time axis and an activation-count axis.
 *
 * Detection is done ON DEVICE purely so the kernel can stop early (plus a
 * fixed number of confirmation rounds) instead of always running
 * max_rounds, bounding trial runtime once interference is seen.
 */
__global__ void
interference_probe_kernel (uint8_t **agg_arr, uint64_t num_agg,
                           uint8_t *probe_addr, uint64_t burst_size,
                           uint64_t max_rounds, uint64_t confirm_rounds,
                           uint64_t threshold_clk,
                           uint64_t *round_elapsed_arr,
                           uint64_t *activation_count_arr,
                           uint64_t *probe_latency_arr,
                           uint64_t *rounds_completed_out,
                           uint64_t *detected_round_out)
{
  uint64_t temp __attribute__ ((unused));
  uint64_t activations = 0;
  uint64_t round_start, probe_start, probe_end;
  uint64_t detected_round = UINT64_MAX;
  uint64_t stop_round = max_rounds;
  uint64_t round;

  for (round = 0; round < max_rounds && round < stop_round; round++)
    {
      round_start = clock64 ();

      for (uint64_t h = 0; h < burst_size; h++)
       {
         uint8_t *a = agg_arr[(round * burst_size + h) % num_agg];
         asm volatile ("{\n\t"
                       "discard.global.L2 [%0], 128;\n\t"
                       "}" ::"l" (a));
         asm volatile ("{\n\t"
                       "ld.u8.global.volatile %0, [%1];\n\t"
                       "}"
                       : "=l" (temp)
                       : "l" (a));
         activations++;
       }

      asm volatile ("{\n\t"
                   "discard.global.L2 [%0], 128;\n\t"
                   "}" ::"l" (probe_addr));
      probe_start = clock64 ();
      asm volatile ("{\n\t"
                   "ld.u8.global.volatile %0, [%1];\n\t"
                   "}"
                   : "=l" (temp)
                   : "l" (probe_addr));
      probe_end = clock64 ();

      round_elapsed_arr[round] = probe_end - round_start;
      activation_count_arr[round] = activations;
      probe_latency_arr[round] = probe_end - probe_start;

      if (detected_round == UINT64_MAX
         && (probe_end - probe_start) >= threshold_clk)
       {
         detected_round = round;
         uint64_t candidate_stop = round + 1 + confirm_rounds;
         stop_round = candidate_stop < max_rounds ? candidate_stop : max_rounds;
       }
    }

  *rounds_completed_out = round;
  *detected_round_out = detected_round;
}

int
main (int argc, char *argv[])
{
  if (argc != 13)
    {
      std::cerr << CLI_PREFIX
               << "usage: interference_probe <row_set_file> <mem_size> "
                  "<agg_row_id> <num_agg> <probe_row_id> <burst_size> "
                  "<max_rounds> <confirm_rounds> <warmup_rounds> "
                  "<threshold_ns, negative = no on-device detection> "
                  "<step> <output_samples_csv>\n";
      return 1;
    }

  std::string row_set_path = argv[1];
  uint64_t mem_size = parse_number (argv[2], "mem_size");
  uint64_t agg_row_id = parse_number (argv[3], "agg_row_id");
  uint64_t num_agg = parse_number (argv[4], "num_agg");
  uint64_t probe_row_id = parse_number (argv[5], "probe_row_id");
  uint64_t burst_size = parse_number (argv[6], "burst_size");
  uint64_t max_rounds = parse_number (argv[7], "max_rounds");
  uint64_t confirm_rounds = parse_number (argv[8], "confirm_rounds");
  uint64_t warmup_rounds = parse_number (argv[9], "warmup_rounds");
  double threshold_ns = std::stod (argv[10]);
  uint64_t step = parse_number (argv[11], "step");
  std::string output_path = argv[12];

  if (num_agg == 0)
    throw std::invalid_argument ("num_agg must be >= 1");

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

  /* Aggressor rows: num_agg consecutive entries in the row-set's own index
   * order, starting at agg_row_id. Probe row: a single, separate entry.
   * Both must come from the same (single-bank) row-set file, so both are
   * implicitly in the same bank. */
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
  for (uint64_t i = 0; i < num_agg; i++)
    agg_host_arr[i] = rows[agg_ids[i]][0];
  gpuErrchk (cudaMemcpy (agg_device_arr, agg_host_arr.get (),
                        sizeof (uint8_t *) * num_agg, cudaMemcpyHostToDevice));

  uint8_t *probe_addr = rows[probe_row_id][0];

  /* Convert the ns threshold (computed offline from pooled baseline
   * samples) into raw clock64() ticks, using the same clock-rate query as
   * toNS()/fromNS would. A negative threshold_ns disables on-device
   * detection (used for pure control/baseline data collection). */
  struct cudaDeviceProp device_prop;
  cudaGetDeviceProperties (&device_prop, 0);
  double clock_rate_hz = (double)device_prop.clockRate * 1000.0;
  uint64_t threshold_clk
     = threshold_ns < 0 ? UINT64_MAX
                        : (uint64_t) (threshold_ns * clock_rate_hz / 1.0e9);

  uint64_t *round_elapsed_device, *activation_count_device,
     *probe_latency_device, *rounds_completed_device, *detected_round_device;
  gpuErrchk (cudaMalloc (&round_elapsed_device, sizeof (uint64_t) * max_rounds));
  gpuErrchk (
     cudaMalloc (&activation_count_device, sizeof (uint64_t) * max_rounds));
  gpuErrchk (cudaMalloc (&probe_latency_device, sizeof (uint64_t) * max_rounds));
  gpuErrchk (cudaMalloc (&rounds_completed_device, sizeof (uint64_t)));
  gpuErrchk (cudaMalloc (&detected_round_device, sizeof (uint64_t)));

  /* Warm-up: run the identical loop (with on-device detection disabled) so
   * the GPU clock/caches reach a steady state before the measured run.
   * Reuses the same kernel so warm-up conditions match the real run. */
  if (warmup_rounds > 0)
    {
      uint64_t *warm_elapsed, *warm_counts, *warm_latency, *warm_completed,
         *warm_detected;
      gpuErrchk (cudaMalloc (&warm_elapsed, sizeof (uint64_t) * warmup_rounds));
      gpuErrchk (cudaMalloc (&warm_counts, sizeof (uint64_t) * warmup_rounds));
      gpuErrchk (cudaMalloc (&warm_latency, sizeof (uint64_t) * warmup_rounds));
      gpuErrchk (cudaMalloc (&warm_completed, sizeof (uint64_t)));
      gpuErrchk (cudaMalloc (&warm_detected, sizeof (uint64_t)));

      interference_probe_kernel<<<1, 1>>> (
         agg_device_arr, num_agg, probe_addr, burst_size, warmup_rounds, 0,
         UINT64_MAX, warm_elapsed, warm_counts, warm_latency, warm_completed,
         warm_detected);
      gpuErrchk (cudaGetLastError ());
      gpuErrchk (cudaDeviceSynchronize ());

      cudaFree (warm_elapsed);
      cudaFree (warm_counts);
      cudaFree (warm_latency);
      cudaFree (warm_completed);
      cudaFree (warm_detected);
    }

  std::cerr << CLI_PREFIX << "burst_size=" << burst_size
           << " max_rounds=" << max_rounds
           << " threshold_ns=" << threshold_ns
           << " (threshold_clk=" << threshold_clk << ")\n";

  interference_probe_kernel<<<1, 1>>> (
     agg_device_arr, num_agg, probe_addr, burst_size, max_rounds,
     confirm_rounds, threshold_clk, round_elapsed_device,
     activation_count_device, probe_latency_device, rounds_completed_device,
     detected_round_device);
  gpuErrchk (cudaGetLastError ());
  gpuErrchk (cudaDeviceSynchronize ());

  uint64_t rounds_completed = 0, detected_round = UINT64_MAX;
  gpuErrchk (cudaMemcpy (&rounds_completed, rounds_completed_device,
                        sizeof (uint64_t), cudaMemcpyDeviceToHost));
  gpuErrchk (cudaMemcpy (&detected_round, detected_round_device,
                        sizeof (uint64_t), cudaMemcpyDeviceToHost));

  std::vector<uint64_t> round_elapsed_host (rounds_completed);
  std::vector<uint64_t> activation_count_host (rounds_completed);
  std::vector<uint64_t> probe_latency_host (rounds_completed);
  gpuErrchk (cudaMemcpy (round_elapsed_host.data (), round_elapsed_device,
                        sizeof (uint64_t) * rounds_completed,
                        cudaMemcpyDeviceToHost));
  gpuErrchk (cudaMemcpy (activation_count_host.data (),
                        activation_count_device,
                        sizeof (uint64_t) * rounds_completed,
                        cudaMemcpyDeviceToHost));
  gpuErrchk (cudaMemcpy (probe_latency_host.data (), probe_latency_device,
                        sizeof (uint64_t) * rounds_completed,
                        cudaMemcpyDeviceToHost));

  std::ofstream out (output_path);
  if (!out)
    throw std::runtime_error ("cannot open output: " + output_path);
  out.exceptions (std::ios::badbit | std::ios::failbit);
  out << "round,cumulative_activation_count,cumulative_elapsed_ns,"
        "round_elapsed_ns,probe_latency_ns,is_detected_round\n";

  uint64_t cumulative_ns = 0;
  for (uint64_t i = 0; i < rounds_completed; i++)
    {
      uint64_t round_elapsed_ns = toNS (round_elapsed_host[i]);
      cumulative_ns += round_elapsed_ns;
      out << i << ',' << activation_count_host[i] << ',' << cumulative_ns
         << ',' << round_elapsed_ns << ',' << toNS (probe_latency_host[i])
         << ',' << (i == detected_round ? 1 : 0) << '\n';
    }
  out.close ();

  /* Recompute W_eff / N_eff in ns/counts from the already-converted host
   * arrays above, rather than re-deriving from raw clock ticks, so the
   * reported scalars always match what's in the CSV. */
  if (detected_round != UINT64_MAX)
    {
      uint64_t w_eff_ns = 0;
      for (uint64_t i = 0; i <= detected_round; i++)
       w_eff_ns += toNS (round_elapsed_host[i]);
      std::cout << CLI_PREFIX << "rounds_completed=" << rounds_completed
               << '\n';
      std::cout << CLI_PREFIX << "detected_round=" << detected_round << '\n';
      std::cout << CLI_PREFIX
               << "N_eff=" << activation_count_host[detected_round] << '\n';
      std::cout << CLI_PREFIX << "W_eff_ns=" << w_eff_ns << '\n';
      std::cout << CLI_PREFIX
               << "observed_latency_ns=" << toNS (probe_latency_host[detected_round])
               << '\n';
    }
  else
    {
      std::cout << CLI_PREFIX << "rounds_completed=" << rounds_completed
               << '\n';
      std::cout << CLI_PREFIX << "detected_round=none\n";
      std::cout << CLI_PREFIX << "N_eff=NA\n";
      std::cout << CLI_PREFIX << "W_eff_ns=NA\n";
      std::cout << CLI_PREFIX << "observed_latency_ns=NA\n";
    }
  std::cout << CLI_PREFIX << "threshold_ns=" << threshold_ns << '\n';

  cudaFree (layout);
  cudaFree (agg_device_arr);
  cudaFree (round_elapsed_device);
  cudaFree (activation_count_device);
  cudaFree (probe_latency_device);
  cudaFree (rounds_completed_device);
  cudaFree (detected_round_device);

  return 0;
}
