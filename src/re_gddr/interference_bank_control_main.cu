/*
 * interference_bank_control: two-bank control for the multi-warp interference
 * probe, run entirely inside ONE cudaMalloc allocation.
 *
 * Why: row/bank placement is not stable between separate cudaMalloc calls, so
 * a row-set file from another process cannot be trusted to give aggressors
 * and a probe in known banks. Here the DRAM conflict mapper
 * (same_allocation_map.cu: discover -> scan twice -> row grouping) is run on
 * the allocation first, then the probe kernel (interference_probe_mw_main.cu)
 * runs on that same allocation:
 *
 *   probe row        : a row of bank 0
 *   samebank         : aggressors = distinct rows of bank 0
 *   diffbank         : aggressors = distinct rows of bank 1
 *   samerow          : aggressors = blocks of ONE bank-0 row (traffic control)
 *   idle             : same launch geometry, aggressors sleep (burst 0)
 *
 * Bank membership comes from the timing-conflict mapper; it is a candidate
 * assignment, cross-checked below by classifying probe-vs-aggressor pairs
 * with the same conflict test. Nothing here identifies REF/RFM, and the
 * access counts are accesses issued, not exact ACTs.
 *
 * The two existing sources are included (not edited) with their main()
 * functions and clashing symbols renamed by the preprocessor.
 */
#define main same_allocation_map_main
#include "same_allocation_map.cu"
#undef main

#define main interference_probe_mw_main_unused
#define CLI_PREFIX CLI_PREFIX_mw_unused
#define parse_number mw_parse_number
#include "interference_probe_mw_main.cu"
#undef parse_number
#undef CLI_PREFIX
#undef main

namespace
{

struct RunParams
{
  uint64_t agg_warps, threads_per_warp, burst_size, max_rounds, warmup_rounds,
      probe_interval_ns, deadline_ms;
};

void
run_probe (const std::vector<uint8_t *> &aggs, uint8_t *probe_addr,
           const RunParams &p, uint64_t burst, const fs::path &csv)
{
  uint8_t **agg_device_arr;
  gpuErrchk (cudaMalloc (&agg_device_arr, sizeof (uint8_t *) * aggs.size ()));
  gpuErrchk (cudaMemcpy (agg_device_arr, aggs.data (),
                         sizeof (uint8_t *) * aggs.size (),
                         cudaMemcpyHostToDevice));
  struct cudaDeviceProp prop;
  cudaGetDeviceProperties (&prop, 0);
  double clock_hz = (double)prop.clockRate * 1000.0;
  uint64_t interval_clk = (uint64_t) (p.probe_interval_ns * clock_hz / 1.0e9);
  uint64_t deadline_clk = (uint64_t) (p.deadline_ms * 1.0e-3 * clock_hz);
  const uint64_t n_counters = p.agg_warps * p.threads_per_warp;
  const uint32_t block_threads = 32 * (p.agg_warps + 1);

  if (p.warmup_rounds > 0)
    {
      DeviceBuffers warm (p.warmup_rounds, n_counters);
      interference_probe_mw_kernel<<<1, block_threads>>> (
          agg_device_arr, aggs.size (), probe_addr, p.agg_warps,
          p.threads_per_warp, burst, p.warmup_rounds, 0, UINT64_MAX,
          interval_clk, 0, deadline_clk, warm.stop_flag, warm.agg_counters,
          warm.probe_start, warm.probe_lat, warm.agg_snapshot,
          warm.rounds_completed, warm.detected_round, warm.termination);
      gpuErrchk (cudaGetLastError ());
      gpuErrchk (cudaDeviceSynchronize ());
    }

  DeviceBuffers buf (p.max_rounds, n_counters);
  interference_probe_mw_kernel<<<1, block_threads>>> (
      agg_device_arr, aggs.size (), probe_addr, p.agg_warps,
      p.threads_per_warp, burst, p.max_rounds, 0, UINT64_MAX, interval_clk, 0,
      deadline_clk, buf.stop_flag, buf.agg_counters, buf.probe_start,
      buf.probe_lat, buf.agg_snapshot, buf.rounds_completed,
      buf.detected_round, buf.termination);
  gpuErrchk (cudaGetLastError ());
  gpuErrchk (cudaDeviceSynchronize ());

  uint64_t rounds = 0;
  gpuErrchk (cudaMemcpy (&rounds, buf.rounds_completed, sizeof (uint64_t),
                         cudaMemcpyDeviceToHost));
  std::vector<uint64_t> start (rounds), lat (rounds), snap (rounds);
  if (rounds > 0)
    {
      gpuErrchk (cudaMemcpy (start.data (), buf.probe_start,
                             sizeof (uint64_t) * rounds,
                             cudaMemcpyDeviceToHost));
      gpuErrchk (cudaMemcpy (lat.data (), buf.probe_lat,
                             sizeof (uint64_t) * rounds,
                             cudaMemcpyDeviceToHost));
      gpuErrchk (cudaMemcpy (snap.data (), buf.agg_snapshot,
                             sizeof (uint64_t) * rounds,
                             cudaMemcpyDeviceToHost));
    }
  auto out = open_output (csv);
  out << "round,cumulative_activation_count,cumulative_elapsed_ns,"
         "round_elapsed_ns,probe_latency_ns,is_detected_round,probe_start_ns\n";
  uint64_t prev = 0;
  for (uint64_t i = 0; i < rounds; i++)
    {
      uint64_t end = toNS (start[i] + lat[i]);
      out << i << ',' << snap[i] << ',' << end << ',' << (end - prev) << ','
          << toNS (lat[i]) << ",0," << toNS (start[i]) << '\n';
      prev = end;
    }
  cudaFree (agg_device_arr);
}

/* Credible rows: groups of exactly 8 offsets (one 2 KiB row at step 256, the
   same criterion as the g8 statistic in run_same_allocation_overnight.sh).
   Larger groups are merged rows and are excluded; the histogram is printed
   and returned so the layout file records it. */
std::vector<std::vector<uint64_t>>
map_bank (Experiment &exp, const Bank &bank, const fs::path &out,
          const std::string &tag, std::string &summary)
{
  auto first = exp.scan (bank.reference, 1);
  auto second = exp.scan (bank.reference, 2);
  std::vector<uint64_t> stable;
  std::set_intersection (first.begin (), first.end (), second.begin (),
                         second.end (), std::back_inserter (stable));
  auto groups = exp.rows (stable, out / ("rows_" + tag + ".txt"),
                          out / ("uncertain_" + tag + ".txt"), 5);
  std::vector<std::vector<uint64_t>> credible;
  std::map<size_t, size_t> sizes;
  for (auto &g : groups)
    {
      ++sizes[g.size () > 16 ? 17 : g.size ()];
      if (g.size () == 8)
        credible.push_back (g);
    }
  summary = tag + " stable_offsets=" + std::to_string (stable.size ())
            + " groups=" + std::to_string (groups.size ())
            + " credible_size8=" + std::to_string (credible.size ())
            + " size_hist(17=>16)=";
  for (auto &e : sizes)
    summary += std::to_string (e.first) + ":" + std::to_string (e.second) + ",";
  std::cout << "bank " << summary << std::endl;
  return credible;
}

} // namespace

int
main (int argc, char **argv)
{
  try
    {
      if (argc < 8 || argc > 16)
        {
          std::cerr << "usage: interference_bank_control SIZE RANGE "
                       "ITERATIONS STEP THRESHOLD DISCOVERY_RANGE OUTPUT_DIR "
                       "[TRIALS=10] [MAX_ROUNDS=20000] [AGG_WARPS=8] "
                       "[NUM_AGG=24] [THREADS_PER_WARP=3] [BURST=16] "
                       "[WARMUP_ROUNDS=2000] [PROBE_INTERVAL_NS=0]\n";
          return 2;
        }
      uint64_t size = mw_parse_number (argv[1], "size");
      uint64_t range = mw_parse_number (argv[2], "range");
      uint64_t iterations = mw_parse_number (argv[3], "iterations");
      uint64_t step = mw_parse_number (argv[4], "step");
      uint64_t threshold = mw_parse_number (argv[5], "threshold");
      uint64_t discovery_range = mw_parse_number (argv[6], "discovery range");
      fs::path output (argv[7]);
      uint64_t trials = argc > 8 ? mw_parse_number (argv[8], "trials") : 10;
      RunParams p;
      p.max_rounds
          = argc > 9 ? mw_parse_number (argv[9], "max rounds") : 20000;
      p.agg_warps = argc > 10 ? mw_parse_number (argv[10], "agg warps") : 8;
      uint64_t num_agg
          = argc > 11 ? mw_parse_number (argv[11], "num agg") : 24;
      p.threads_per_warp
          = argc > 12 ? mw_parse_number (argv[12], "threads per warp") : 3;
      p.burst_size = argc > 13 ? mw_parse_number (argv[13], "burst") : 16;
      p.warmup_rounds
          = argc > 14 ? mw_parse_number (argv[14], "warmup") : 2000;
      p.probe_interval_ns
          = argc > 15 ? mw_parse_number (argv[15], "probe interval") : 0;
      p.deadline_ms = 2000;
      if (p.agg_warps < 1 || p.agg_warps > 31 || p.threads_per_warp < 1
          || p.threads_per_warp > 32 || num_agg == 0 || trials == 0
          || p.max_rounds == 0 || range > size || discovery_range > range
          || step < 128 || step % 128 != 0)
        throw std::invalid_argument ("invalid arguments");
      if (fs::exists (output) && !fs::is_empty (output))
        throw std::runtime_error ("output directory is not empty");
      fs::create_directories (output / "samples");

      re_gddr::ConflictProber probe (2, size, range, iterations, step);
      Experiment exp (probe, range, step, threshold);
      uint64_t baseline = 0;
      for (int i = 0; i < 100000; ++i)
        baseline = exp.self (0);
      std::cout << "one allocation, size=" << size << " range=" << range
                << " warmup_base_ns=" << baseline << std::endl;

      auto banks = exp.discover (2, discovery_range);
      if (banks.size () < 2)
        throw std::runtime_error ("need two candidate banks, found "
                                  + std::to_string (banks.size ()));
      Relation cross = exp.classify (banks[0].reference, banks[1].reference);
      std::cout << "bank0/bank1 reference relation=" << relation_name (cross)
                << std::endl;
      if (cross == Relation::conflict)
        throw std::runtime_error ("bank references conflict: not two banks");

      std::string sum0, sum1;
      auto b0 = map_bank (exp, banks[0], output, "bank0", sum0);
      auto b1 = map_bank (exp, banks[1], output, "bank1", sum1);
      size_t probe_idx = b0.size () * 3 / 4;
      size_t start0 = b0.size () / 8, start1 = b1.size () / 8;
      if (b0.size () < num_agg + 2 || b1.size () < start1 + num_agg
          || start0 + num_agg > probe_idx)
        throw std::runtime_error (
            "not enough credible rows per bank for num_agg (increase RANGE)");

      uint8_t *layout = probe.get_addr_layout ();
      uint64_t probe_off = b0[probe_idx].front ();
      uint8_t *probe_addr = layout + probe_off;

      std::vector<uint8_t *> same, diff, samerow;
      std::vector<uint64_t> same_off, diff_off;
      const auto &row = b0[start0];
      for (uint64_t i = 0; i < num_agg; i++)
        {
          same_off.push_back (b0[start0 + i].front ());
          diff_off.push_back (b1[start1 + i].front ());
          same.push_back (layout + same_off.back ());
          diff.push_back (layout + diff_off.back ());
        }
      for (uint64_t i = 0; i < num_agg; i++)
        samerow.push_back (layout + row[i % row.size ()]);

      /* Cross-check with the same conflict test: bank-0 aggressor rows
         should conflict with the probe row, bank-1 rows should not. */
      std::map<std::string, int> same_rel, diff_rel;
      for (uint64_t i = 0; i < num_agg; i++)
        {
          ++same_rel[relation_name (exp.classify (probe_off, same_off[i]))];
          ++diff_rel[relation_name (exp.classify (probe_off, diff_off[i]))];
        }
      auto describe = [] (const std::map<std::string, int> &m) {
        std::string s;
        for (auto &e : m)
          s += e.first + "=" + std::to_string (e.second) + " ";
        return s;
      };
      std::cout << "probe_offset=" << probe_off << "\nsamebank pair check: "
                << describe (same_rel) << "\ndiffbank pair check: "
                << describe (diff_rel) << std::endl;
      {
        auto lf = open_output (output / "layout.txt");
        lf << "probe_offset\t" << probe_off << '\n'
           << "mapping\t" << sum0 << '\n'
           << "mapping\t" << sum1 << '\n';
        for (uint64_t i = 0; i < num_agg; i++)
          lf << "samebank\t" << same_off[i] << "\ndiffbank\t" << diff_off[i]
             << '\n';
        lf << "same_bank_pair_check\t" << describe (same_rel) << '\n'
           << "diff_bank_pair_check\t" << describe (diff_rel) << '\n';
      }

      struct Cond
      {
        const char *name;
        const std::vector<uint8_t *> *aggs;
        uint64_t burst;
      };
      Cond conds[] = { { "idle", &same, 0 },
                       { "samebank", &same, p.burst_size },
                       { "diffbank", &diff, p.burst_size },
                       { "samerow", &samerow, p.burst_size } };
      const uint64_t order[4][4] = {
        { 0, 1, 3, 2 },
        { 1, 2, 0, 3 },
        { 2, 3, 1, 0 },
        { 3, 0, 2, 1 },
      };
      {
        auto manifest = open_output (output / "condition_order.csv");
        manifest << "trial,position,condition,sample_file\n";
        for (uint64_t t = 0; t < trials; ++t)
          for (uint64_t position = 0; position < 4; ++position)
            {
              const auto &c = conds[order[t % 4][position]];
              manifest << t << ',' << position << ',' << c.name << ','
                       << c.name << '_' << t << ".csv\n";
            }
      }
      for (uint64_t t = 0; t < trials; ++t)
        for (uint64_t position = 0; position < 4; ++position)
          {
            auto &c = conds[order[t % 4][position]];
            fs::path csv = output / "samples"
                           / (std::string (c.name) + "_" + std::to_string (t)
                              + ".csv");
            run_probe (*c.aggs, probe_addr, p, c.burst, csv);
            std::cout << "trial " << t << " " << c.name << " done"
                      << std::endl;
          }
      std::cout << "complete; outputs: " << output.string () << std::endl;
      return 0;
    }
  catch (const std::exception &error)
    {
      std::cerr << "interference_bank_control: " << error.what () << '\n';
      return 1;
    }
}
