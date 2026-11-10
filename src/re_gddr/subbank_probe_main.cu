#include <rh_utils.cuh>

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

/*
 * subbank_probe: two-stage reverse-engineering of per-SUB-BANK RFM counters.
 *
 * Background
 * ----------
 * On this GPU each physical DRAM bank is split into 3 sub-banks, and the RFM
 * (Refresh Management) activation counter (RAA) is maintained PER SUB-BANK.
 * To trigger RFM you must concentrate ACTIVATE commands on the rows of ONE
 * sub-bank; activations spread across the 3 sub-banks only raise each counter
 * at ~1/3 the rate and may never cross the threshold.
 *
 * Row-buffer-conflict discovery (same_allocation_map) only resolves addresses
 * to a *bank* (the 3 sub-banks share the bank's row buffer, so rows in
 * different sub-banks still mutually conflict and get grouped together). This
 * tool takes one bank's row-set file (rows_<ref>.txt) and splits it into its
 * 3 sub-banks, then hammers one sub-bank to observe RFM onset.
 *
 * Stage 1 - sub-bank partition via the RFM counter itself
 * -------------------------------------------------------
 * Alternately hammering two DIFFERENT rows a,b of the same bank forces one
 * ACTIVATE per access (row switch). Every access is already a row-buffer
 * conflict, so the baseline latency is the (high) conflict band; an RFM/REF
 * stall shows up as an EXTRA spike above that band. We count the cumulative
 * activations until that first spike -- N_trigger(a,b):
 *
 *   - a,b in the SAME sub-bank : both ACTs feed one RAA counter, so it
 *     reaches the threshold after ~T activations          -> small N_trigger.
 *   - a,b in DIFFERENT sub-banks: the ACTs split across two counters, so
 *     ~2T total activations are needed before either fires -> large N_trigger.
 *
 * So small N_trigger == same sub-bank. We measure N_trigger for a sample of
 * row pairs and union-find the rows into sub-bank clusters.
 *
 * Stage 2 - concentrate on one sub-bank and trace RFM onset
 * ---------------------------------------------------------
 * Round-robin hammer ALL rows of one resolved sub-bank (max ACT concentration
 * on a single RAA counter) and keep every access latency plus its cumulative
 * activation count. The analyzer looks for extra refresh stalls appearing
 * above the plain ~tREFI floor as the activation count climbs. A "spread"
 * control set (one row per sub-bank) is also traced: if the sub-bank theory
 * holds, the concentrated set should reach RFM onset in roughly 1/3 the
 * activations of the spread set.
 *
 * This tool reuses the interference_probe file-handoff model (read a row-set
 * file, apply the offsets to a fresh allocation of the SAME size). As with
 * interference_probe, offset->bank mapping is assumed stable for a fixed
 * allocation size; run MEM_SIZE equal to the same_allocation_map SIZE that
 * produced the row-set file.
 */

std::string CLI_PREFIX = "(subbank-probe): ";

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

std::ofstream
open_output (const fs::path &path)
{
  std::ofstream out (path);
  if (!out)
    throw std::runtime_error ("cannot open output: " + path.string ());
  out.exceptions (std::ios::badbit | std::ios::failbit);
  return out;
}

/* Minimal union-find over row-set indices for sub-bank clustering. */
struct UnionFind
{
  std::vector<uint64_t> parent;
  explicit UnionFind (uint64_t n) : parent (n)
  {
    std::iota (parent.begin (), parent.end (), 0);
  }
  uint64_t
  find (uint64_t x)
  {
    while (parent[x] != x)
      x = parent[x] = parent[parent[x]];
    return x;
  }
  void
  unite (uint64_t a, uint64_t b)
  {
    parent[find (a)] = find (b);
  }
};

} // namespace

/*
 * Single-thread hammer+probe kernel. Round-robins discard+timed-reload over
 * `num_agg` aggressor addresses (num_agg >= 2 forces one ACTIVATE per access)
 * for up to `max_acts` accesses. Records every access latency (clock64 ticks)
 * in lat_out when non-null, and the cumulative activation count of the first
 * access whose latency exceeds threshold_clk (after warmup) in first_spike_out.
 * Stops `confirm_acts` accesses after the first spike to bound runtime when
 * on-device detection is enabled (threshold_clk < UINT64_MAX).
 */
__global__ void
subbank_hammer_probe_kernel (uint8_t **agg, uint64_t num_agg,
                             uint64_t max_acts, uint64_t warmup_acts,
                             uint64_t threshold_clk, uint64_t confirm_acts,
                             uint64_t *lat_out, uint64_t *first_spike_out,
                             uint64_t *done_acts_out)
{
  uint64_t temp __attribute__ ((unused));
  uint64_t first_spike = UINT64_MAX;
  uint64_t stop = max_acts;
  uint64_t i = 0;

  for (; i < max_acts && i < stop; i++)
    {
      uint8_t *a = agg[i % num_agg];
      asm volatile ("{\n\t"
                    "discard.global.L2 [%0], 128;\n\t"
                    "}" ::"l" (a));
      uint64_t start = clock64 ();
      asm volatile ("{\n\t"
                    "ld.u8.global.volatile %0, [%1];\n\t"
                    "}"
                    : "=l" (temp)
                    : "l" (a));
      uint64_t end = clock64 ();
      uint64_t lat = end - start;

      if (lat_out)
        lat_out[i] = lat;

      if (first_spike == UINT64_MAX && i >= warmup_acts && lat >= threshold_clk)
        {
          first_spike = i;
          /* confirm_acts == UINT64_MAX means "record onset but keep running
           * to max_acts" (full stage-2 trace); otherwise bound the run. */
          if (confirm_acts != UINT64_MAX)
            {
              uint64_t cand = i + 1 + confirm_acts;
              stop = cand < max_acts ? cand : max_acts;
            }
        }
    }

  *first_spike_out = first_spike;
  *done_acts_out = i;
}

namespace
{

struct Device
{
  uint8_t **agg_dev = nullptr;
  uint64_t cap = 0;
  uint64_t *lat_dev = nullptr;
  uint64_t lat_cap = 0;
  uint64_t *first_spike_dev = nullptr;
  uint64_t *done_dev = nullptr;

  Device (uint64_t agg_cap, uint64_t lat_capacity) : cap (agg_cap),
                                                      lat_cap (lat_capacity)
  {
    gpuErrchk (cudaMalloc (&agg_dev, sizeof (uint8_t *) * cap));
    if (lat_cap)
      gpuErrchk (cudaMalloc (&lat_dev, sizeof (uint64_t) * lat_cap));
    gpuErrchk (cudaMalloc (&first_spike_dev, sizeof (uint64_t)));
    gpuErrchk (cudaMalloc (&done_dev, sizeof (uint64_t)));
  }
  ~Device ()
  {
    cudaFree (agg_dev);
    if (lat_dev)
      cudaFree (lat_dev);
    cudaFree (first_spike_dev);
    cudaFree (done_dev);
  }
};

/* Runs the kernel once. Returns first-spike cumulative activation count
 * (UINT64_MAX if none within max_acts). When lat_host != nullptr, copies back
 * the per-access latencies (up to the number actually performed). */
uint64_t
run_once (Device &dev, const std::vector<uint8_t *> &agg, uint64_t max_acts,
          uint64_t warmup_acts, uint64_t threshold_clk, uint64_t confirm_acts,
          bool record_latency, std::vector<uint64_t> *lat_host = nullptr)
{
  if (agg.size () > dev.cap)
    throw std::runtime_error ("aggressor count exceeds device capacity");
  if (record_latency && max_acts > dev.lat_cap)
    throw std::runtime_error ("max_acts exceeds latency buffer capacity");

  gpuErrchk (cudaMemcpy (dev.agg_dev, agg.data (),
                         sizeof (uint8_t *) * agg.size (),
                         cudaMemcpyHostToDevice));

  subbank_hammer_probe_kernel<<<1, 1>>> (
      dev.agg_dev, agg.size (), max_acts, warmup_acts, threshold_clk,
      confirm_acts, record_latency ? dev.lat_dev : nullptr,
      dev.first_spike_dev, dev.done_dev);
  gpuErrchk (cudaGetLastError ());
  gpuErrchk (cudaDeviceSynchronize ());

  uint64_t first_spike = 0, done = 0;
  gpuErrchk (cudaMemcpy (&first_spike, dev.first_spike_dev, sizeof (uint64_t),
                         cudaMemcpyDeviceToHost));
  gpuErrchk (cudaMemcpy (&done, dev.done_dev, sizeof (uint64_t),
                         cudaMemcpyDeviceToHost));
  if (record_latency && lat_host)
    {
      lat_host->resize (done);
      if (done)
        gpuErrchk (cudaMemcpy (lat_host->data (), dev.lat_dev,
                               sizeof (uint64_t) * done,
                               cudaMemcpyDeviceToHost));
    }
  return first_spike;
}

uint64_t
median (std::vector<uint64_t> v)
{
  if (v.empty ())
    return 0;
  std::sort (v.begin (), v.end ());
  return v[v.size () / 2];
}

} // namespace

int
main (int argc, char *argv[])
{
  try
    {
      if (argc < 5 || argc > 14)
        {
          std::cerr
              << CLI_PREFIX
              << "usage: subbank_probe ROW_SET_FILE MEM_SIZE STEP OUTPUT_DIR\n"
                 "       [K_REPS] [STAGE1_ACTS] [WARMUP_ACTS] [MAD_K] "
                 "[CONFIRM_ACTS]\n"
                 "       [NUM_SUBBANKS] [STAGE2_ACTS] [MAX_AGG] [STAGE1_PAIRS]\n"
                 "  ROW_SET_FILE : rows_<ref>.txt from same_allocation_map "
                 "(one bank)\n"
                 "  MEM_SIZE     : allocation size in bytes (== the "
                 "same_allocation_map SIZE)\n"
                 "  STEP         : row step used during discovery (128 or "
                 "256)\n"
                 "  K_REPS       : representative rows sampled for stage-1 "
                 "clustering (default 24)\n"
                 "  STAGE1_ACTS  : max activations per pair test (default "
                 "4000000)\n"
                 "  WARMUP_ACTS  : accesses ignored before spike detection "
                 "(default 4000)\n"
                 "  MAD_K        : spike threshold = median + MAD_K*MAD of "
                 "calibration (default 6)\n"
                 "  CONFIRM_ACTS : accesses to continue after first spike "
                 "(default 64)\n"
                 "  NUM_SUBBANKS : expected sub-banks per bank (default 3)\n"
                 "  STAGE2_ACTS  : accesses in each stage-2 trace (default "
                 "5000000)\n"
                 "  MAX_AGG      : cap on aggressor rows per stage-2 set "
                 "(default 16)\n"
                 "  STAGE1_PAIRS : 0 = all representative pairs (default); N>0 "
                 "= sample N random pairs\n";
          return 1;
        }

      std::string row_set_path = argv[1];
      uint64_t mem_size = parse_number (argv[2], "MEM_SIZE");
      uint64_t step = parse_number (argv[3], "STEP");
      fs::path output (argv[4]);
      uint64_t k_reps = argc > 5 ? parse_number (argv[5], "K_REPS") : 24;
      uint64_t stage1_acts
          = argc > 6 ? parse_number (argv[6], "STAGE1_ACTS") : 4000000;
      uint64_t warmup_acts
          = argc > 7 ? parse_number (argv[7], "WARMUP_ACTS") : 4000;
      uint64_t mad_k = argc > 8 ? parse_number (argv[8], "MAD_K") : 6;
      uint64_t confirm_acts
          = argc > 9 ? parse_number (argv[9], "CONFIRM_ACTS") : 64;
      uint64_t num_subbanks
          = argc > 10 ? parse_number (argv[10], "NUM_SUBBANKS") : 3;
      uint64_t stage2_acts
          = argc > 11 ? parse_number (argv[11], "STAGE2_ACTS") : 5000000;
      uint64_t max_agg = argc > 12 ? parse_number (argv[12], "MAX_AGG") : 16;
      uint64_t stage1_pairs
          = argc > 13 ? parse_number (argv[13], "STAGE1_PAIRS") : 0;

      if (step != 128 && step != 256)
        throw std::invalid_argument ("STEP must be 128 or 256");
      if (k_reps < 2 || num_subbanks < 1 || stage1_acts == 0
          || stage2_acts == 0 || max_agg < 2 || warmup_acts >= stage1_acts)
        throw std::invalid_argument ("invalid numeric argument(s)");
      if (fs::exists (output) && !fs::is_empty (output))
        throw std::runtime_error ("output directory is not empty: "
                                  + output.string ());
      fs::create_directories (output);

      uint8_t *layout = nullptr;
      gpuErrchk (cudaMalloc (&layout, mem_size));

      std::ifstream row_set_file (row_set_path);
      if (!row_set_file)
        throw std::runtime_error ("cannot open row-set file: " + row_set_path);
      RowList rows = read_row_from_file (row_set_file, layout);
      row_set_file.close ();
      if (rows.size () < 2)
        throw std::runtime_error ("row-set file has fewer than 2 rows");

      /* Pattern-fill and flush like interference_probe so every access path is
       * identical and nothing is served from L2. */
      std::vector<uint64_t> all_ids (rows.size ());
      std::iota (all_ids.begin (), all_ids.end (), 0);
      set_rows (rows, all_ids, MEM_PAT::AGGRES_PAT, step);
      evict_L2cache (layout);
      clear_L2cache_rows (rows, all_ids, step);

      uint64_t n = rows.size ();
      k_reps = std::min<uint64_t> (k_reps, n);

      /* Evenly-spaced representative row indices across the row-set. */
      std::vector<uint64_t> rep (k_reps);
      for (uint64_t k = 0; k < k_reps; k++)
        rep[k] = k_reps == 1 ? 0 : k * (n - 1) / (k_reps - 1);
      rep.erase (std::unique (rep.begin (), rep.end ()), rep.end ());
      k_reps = rep.size ();

      auto offset_of = [&] (uint64_t row_id) -> uint64_t {
        return (uint64_t) (rows[row_id][0] - layout);
      };

      Device dev (std::max<uint64_t> (max_agg, 2), stage2_acts);

      /* ---- Calibrate spike threshold on the first representative pair ---- */
      std::vector<uint64_t> calib;
      uint64_t calib_acts = std::min<uint64_t> (stage2_acts,
                                                std::max<uint64_t> (
                                                    warmup_acts + 50000, 100000));
      {
        std::vector<uint8_t *> pair = { rows[rep[0]][0], rows[rep[1]][0] };
        run_once (dev, pair, calib_acts, 0, UINT64_MAX, 0, true, &calib);
      }
      if (calib.size () <= warmup_acts)
        throw std::runtime_error ("calibration produced too few samples");
      std::vector<uint64_t> post (calib.begin () + warmup_acts, calib.end ());
      uint64_t base_med = median (post);
      std::vector<uint64_t> devs;
      devs.reserve (post.size ());
      for (uint64_t x : post)
        devs.push_back (x > base_med ? x - base_med : base_med - x);
      uint64_t mad = median (devs);
      uint64_t threshold_clk
          = mad > base_med / 50 ? base_med + mad_k * mad : base_med * 3 / 2;
      std::cerr << CLI_PREFIX << "calibration: conflict_median=" << base_med
                << " clk  MAD=" << mad << " clk  spike_threshold="
                << threshold_clk << " clk\n";

      /* ---- Stage 1: pairwise N_trigger over representative pairs ---- */
      struct PairResult
      {
        uint64_t i, j, n_trigger;
      };
      std::vector<PairResult> pairs;
      std::vector<std::pair<uint64_t, uint64_t>> pair_ids;
      for (uint64_t i = 0; i < k_reps; i++)
        for (uint64_t j = i + 1; j < k_reps; j++)
          pair_ids.push_back ({ i, j });
      if (stage1_pairs > 0 && stage1_pairs < pair_ids.size ())
        {
          std::mt19937_64 rng (42);
          std::shuffle (pair_ids.begin (), pair_ids.end (), rng);
          pair_ids.resize (stage1_pairs);
        }

      auto stage1_file = open_output (output / "stage1_pairs.csv");
      stage1_file << "rep_i,rep_j,row_i,row_j,off_i,off_j,n_trigger_acts\n";
      uint64_t min_trigger = UINT64_MAX;
      for (auto &pr : pair_ids)
        {
          uint64_t ri = rep[pr.first], rj = rep[pr.second];
          std::vector<uint8_t *> pair = { rows[ri][0], rows[rj][0] };
          uint64_t nt = run_once (dev, pair, stage1_acts, warmup_acts,
                                  threshold_clk, confirm_acts, false);
          pairs.push_back ({ pr.first, pr.second, nt });
          stage1_file << pr.first << ',' << pr.second << ',' << ri << ',' << rj
                      << ',' << offset_of (ri) << ',' << offset_of (rj) << ','
                      << (nt == UINT64_MAX ? -1
                                           : (long long) nt)
                      << '\n';
          if (nt != UINT64_MAX)
            min_trigger = std::min (min_trigger, nt);
        }
      stage1_file.close ();

      if (min_trigger == UINT64_MAX)
        throw std::runtime_error (
            "no pair reached an RFM spike within STAGE1_ACTS; increase "
            "STAGE1_ACTS or lower MAD_K");

      /* Same sub-bank == low N_trigger. Union representatives whose pair
       * trigger is within the low mode (<= 1.5x the global minimum). */
      uint64_t cutoff = min_trigger + min_trigger / 2;
      UnionFind uf (k_reps);
      for (auto &p : pairs)
        if (p.n_trigger != UINT64_MAX && p.n_trigger <= cutoff)
          uf.unite (p.i, p.j);

      std::map<uint64_t, std::vector<uint64_t>> clusters;
      for (uint64_t k = 0; k < k_reps; k++)
        clusters[uf.find (k)].push_back (k);

      /* Order clusters by size (largest == best pump candidate). */
      std::vector<std::vector<uint64_t>> subbanks;
      for (auto &kv : clusters)
        subbanks.push_back (kv.second);
      std::sort (subbanks.begin (), subbanks.end (),
                 [] (const auto &a, const auto &b) {
                   return a.size () > b.size ();
                 });

      auto sb_file = open_output (output / "subbanks.csv");
      sb_file << "subbank_label,rep_index,row_id,offset\n";
      for (size_t s = 0; s < subbanks.size (); s++)
        for (uint64_t k : subbanks[s])
          sb_file << s << ',' << k << ',' << rep[k] << ',' << offset_of (rep[k])
                  << '\n';
      sb_file.close ();

      std::cerr << CLI_PREFIX << "stage1: min_trigger=" << min_trigger
                << " cutoff=" << cutoff << " clusters=" << subbanks.size ()
                << " (sizes";
      for (auto &s : subbanks)
        std::cerr << ' ' << s.size ();
      std::cerr << "); expected " << num_subbanks << "\n";

      /* ---- Stage 2: concentrate on the largest sub-bank, trace RFM ---- */
      auto write_trace = [&] (const fs::path &path,
                              const std::vector<uint64_t> &lat) {
        auto out = open_output (path);
        out << "access_index,cumulative_acts,latency_ns\n";
        for (uint64_t i = 0; i < lat.size (); i++)
          out << i << ',' << (i + 1) << ',' << toNS (lat[i]) << '\n';
      };

      auto summary = open_output (output / "summary.txt");
      summary << "row_set=" << row_set_path << "\nmem_size=" << mem_size
              << "\nstep=" << step << "\nrows=" << n << "\nk_reps=" << k_reps
              << "\nconflict_median_clk=" << base_med << "\nmad_clk=" << mad
              << "\nspike_threshold_clk=" << threshold_clk
              << "\nmin_trigger_acts=" << min_trigger << "\ncutoff_acts="
              << cutoff << "\nclusters=" << subbanks.size () << '\n';

      const auto &best = subbanks.front ();
      if (best.size () >= 2)
        {
          std::vector<uint8_t *> agg;
          for (uint64_t k : best)
            {
              if (agg.size () >= max_agg)
                break;
              agg.push_back (rows[rep[k]][0]);
            }
          std::vector<uint64_t> lat;
          uint64_t onset = run_once (dev, agg, stage2_acts, warmup_acts,
                                     threshold_clk, UINT64_MAX, true, &lat);
          write_trace (output / "stage2_concentrated_trace.csv", lat);
          summary << "concentrated_agg=" << agg.size ()
                  << " onset_acts="
                  << (onset == UINT64_MAX ? -1 : (long long) onset) << '\n';
          std::cerr << CLI_PREFIX << "stage2 concentrated: agg=" << agg.size ()
                    << " onset_acts="
                    << (onset == UINT64_MAX ? -1 : (long long) onset) << "\n";
        }
      else
        summary << "concentrated_agg=0 (largest cluster < 2 rows)\n";

      /* Spread control: one representative from each of up to num_subbanks
       * clusters. Should reach onset much later than the concentrated set. */
      if (subbanks.size () >= 2)
        {
          std::vector<uint8_t *> spread;
          for (size_t s = 0; s < subbanks.size () && spread.size () < num_subbanks
                             && spread.size () < max_agg;
               s++)
            spread.push_back (rows[rep[subbanks[s].front ()]][0]);
          if (spread.size () >= 2)
            {
              std::vector<uint64_t> lat;
              uint64_t onset = run_once (dev, spread, stage2_acts, warmup_acts,
                                         threshold_clk, UINT64_MAX, true, &lat);
              write_trace (output / "stage2_spread_trace.csv", lat);
              summary << "spread_agg=" << spread.size () << " onset_acts="
                      << (onset == UINT64_MAX ? -1 : (long long) onset) << '\n';
              std::cerr << CLI_PREFIX << "stage2 spread control: agg="
                        << spread.size () << " onset_acts="
                        << (onset == UINT64_MAX ? -1 : (long long) onset)
                        << "\n";
            }
        }
      summary.close ();

      std::cout << "complete; outputs in: " << output.string () << std::endl;
      cudaFree (layout);
      return 0;
    }
  catch (const std::exception &error)
    {
      std::cerr << "subbank_probe: " << error.what () << '\n';
      return 1;
    }
}
