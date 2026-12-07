#include "drama_conflict_prober.cuh"
#include <rh_impls.cuh>
#include <rh_utils.cuh>

#include <algorithm>
#include <charconv>
#include <filesystem>
#include <iostream>
#include <limits>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

std::string CLI_PREFIX = "(same-allocation-map): ";

namespace
{
constexpr uint64_t confirmations = 5;
constexpr uint64_t required = 4;
constexpr uint64_t tolerance = 30;
constexpr uint64_t refresh_interval = 512;
constexpr uint64_t min_credible_group_size = 8;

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

enum class Relation
{
  conflict,
  no_conflict,
  uncertain
};

const char *
relation_name (Relation relation)
{
  switch (relation)
    {
    case Relation::conflict:
      return "conflict";
    case Relation::no_conflict:
      return "no_conflict";
    case Relation::uncertain:
      return "uncertain";
    }
  throw std::logic_error ("invalid relation");
}

struct Bank
{
  uint64_t reference;
  uint64_t partner;
};

class Experiment
{
  re_gddr::ConflictProber &probe;
  const uint64_t range;
  const uint64_t step;
  const uint64_t threshold;

  uint64_t
  measure (uint64_t a, uint64_t b)
  {
    probe.set_addr_lst_host (0, a);
    probe.set_addr_lst_host (1, b);
    return probe.repeat_n_addr_exp ();
  }

  bool
  above_cutoff (uint64_t pair, uint64_t baseline) const
  {
    return pair > baseline && pair - baseline > threshold;
  }

public:
  Experiment (re_gddr::ConflictProber &p, uint64_t r, uint64_t s, uint64_t t)
      : probe (p), range (r), step (s), threshold (t)
  {
  }

  uint64_t
  self (uint64_t a)
  {
    return measure (a, a);
  }

  Relation
  classify (uint64_t a, uint64_t b)
  {
    if (a == b)
      return Relation::no_conflict;
    uint64_t conflicts = 0, nonconflicts = 0;
    for (uint64_t i = 0; i < confirmations; ++i)
      {
        uint64_t baseline = self (a);
        uint64_t pair = measure (a, b);
        uint64_t other_self = self (b);
        uint64_t difference = baseline > other_self ? baseline - other_self
                                                     : other_self - baseline;
        if (difference > tolerance)
          continue;
        if (above_cutoff (pair, baseline))
          ++conflicts;
        else
          ++nonconflicts;
      }
    if (conflicts >= required)
      return Relation::conflict;
    if (nonconflicts >= required)
      return Relation::no_conflict;
    return Relation::uncertain;
  }

  bool
  find_partner (uint64_t reference, uint64_t &partner)
  {
    uint64_t baseline = self (reference);
    uint64_t scanned = 0;
    for (uint64_t candidate = 0; candidate < range; candidate += step)
      {
        if (scanned++ % refresh_interval == 0)
          baseline = self (reference);
        if (candidate == reference
            || !above_cutoff (measure (reference, candidate), baseline))
          continue;
        if (classify (reference, candidate) == Relation::conflict)
          {
            partner = candidate;
            return true;
          }
      }
    return false;
  }

  std::vector<Bank>
  discover (uint64_t max_banks, uint64_t search_range)
  {
    std::vector<Bank> banks;
    uint64_t uncertain = 0, no_partner = 0;
    for (uint64_t candidate = 0;
         candidate < search_range && banks.size () < max_banks;
         candidate += step)
      {
        bool seen = false, ambiguous = false;
        for (const auto &bank : banks)
          {
            Relation first = classify (candidate, bank.reference);
            Relation second = classify (candidate, bank.partner);
            if (first == Relation::conflict || second == Relation::conflict)
              {
                seen = true;
                break;
              }
            if (first == Relation::uncertain || second == Relation::uncertain)
              ambiguous = true;
          }
        if (seen)
          continue;
        if (ambiguous)
          {
            ++uncertain;
            continue;
          }
        uint64_t partner;
        if (!find_partner (candidate, partner))
          {
            ++no_partner;
            continue;
          }
        banks.push_back ({ candidate, partner });
        std::cout << "candidate bank " << banks.size () << ": reference="
                  << candidate << " partner=" << partner << std::endl;
      }
    std::cout << "discovery uncertain=" << uncertain
              << " without_partner=" << no_partner << std::endl;
    return banks;
  }

  std::vector<uint64_t>
  scan (uint64_t reference, unsigned run)
  {
    std::vector<uint64_t> offsets;
    uint64_t baseline = self (reference);
    uint64_t scanned = 0, candidates = 0, controls = 0, control_spikes = 0;
    uint64_t min_base = std::numeric_limits<uint64_t>::max (), max_base = 0;
    for (uint64_t candidate = 0; candidate < range; candidate += step)
      {
        if (scanned++ % refresh_interval == 0)
          {
            baseline = self (reference);
            min_base = std::min (min_base, baseline);
            max_base = std::max (max_base, baseline);
            ++controls;
            if (above_cutoff (self (reference), baseline))
              ++control_spikes;
          }
        if (candidate == reference
            || !above_cutoff (measure (reference, candidate), baseline))
          continue;
        ++candidates;
        if (classify (reference, candidate) == Relation::conflict)
          offsets.push_back (candidate);
      }
    std::cout << "reference=" << reference << " scan=" << run
              << " candidates=" << candidates << " accepted=" << offsets.size ()
              << " local_base_ns=" << min_base << ".." << max_base
              << " self_control_spikes=" << control_spikes << "/" << controls
              << std::endl;
    return offsets;
  }

  std::vector<std::vector<uint64_t>>
  rows (const std::vector<uint64_t> &offsets, const fs::path &row_path,
        const fs::path &uncertain_path, size_t lookback = 5)
  {
    std::vector<std::vector<uint64_t>> groups;
    auto uncertain_file = open_output (uncertain_path);
    for (uint64_t offset : offsets)
      {
        bool placed = false, uncertain = false;
        size_t examined = 0;
        for (auto it = groups.rbegin (); it != groups.rend () && examined < lookback;
             ++it, ++examined)
          {
            Relation relation = classify (offset, it->front ());
            if (relation == Relation::no_conflict)
              {
                it->push_back (offset);
                placed = true;
                break;
              }
            if (relation == Relation::uncertain)
              uncertain = true;
          }
        if (!placed && uncertain)
          uncertain_file << offset << '\n';
        else if (!placed)
          groups.push_back ({ offset });
      }
    auto out = open_output (row_path);
    std::map<size_t, size_t> sizes;
    for (const auto &group : groups)
      {
        ++sizes[group.size ()];
        for (uint64_t offset : group)
          out << offset << '\t';
        out << '\n';
      }
    std::cout << "rows=" << groups.size () << " group_sizes";
    for (const auto &entry : sizes)
      std::cout << " " << entry.first << ":" << entry.second;
    std::cout << std::endl;
    return groups;
  }
};

void
write_offsets (const fs::path &path, const std::vector<uint64_t> &offsets)
{
  auto out = open_output (path);
  for (uint64_t value : offsets)
    out << value << '\n';
}

/**
 * Runs the project's existing double-sided hammer kernel against rows
 * already grouped by Experiment::rows(), reusing the SAME live allocation
 * (no file handoff, no second cudaMalloc). Only groups with
 * >= min_credible_group_size members are used, since smaller groups are more
 * likely to be incomplete / miscategorized rows (see rows() heuristic above).
 * Each row contributes up to min_credible_group_size addresses to its
 * eviction set, matching verify_all_content()'s own cap.
 *
 * By default (num_warp == 0) this uses the same single-threaded
 * start_simple_hammer kernel as before. When num_warp > 0, it instead uses
 * start_multi_warp_hammer with the caller-supplied num_warp/num_thread/
 * delay/period, matching src/hammer/gpu_hammer.cu's multi-warp,
 * refresh-sync-delay hammering configuration (same kernel, same argument
 * semantics: it, n=num_warp, k=num_thread, len=aggressors.size(), delay,
 * period), still inside this same live allocation.
 *
 * Sweeps up to `sweep_count` distinct victim starting positions, evenly
 * spaced across the credible rows, so a multi-hour campaign spends its time
 * budget hammering many different physical rows instead of re-paying the
 * (much more expensive) discovery+scan cost repeatedly. Stops early once a
 * bit flip is found if `stop_on_flip` is set.
 */
void
hammer_bank (const std::string &prefix,
            const std::vector<std::vector<uint64_t>> &groups, uint8_t *layout,
            uint64_t pattern_step, uint64_t hammer_iterations,
            uint64_t num_victims, uint64_t sweep_count, bool stop_on_flip,
            const fs::path &log_path, uint64_t num_warp = 0,
            uint64_t num_thread = 0, uint64_t delay = 0, uint64_t period = 1)
{
  RowList rows;
  for (const auto &group : groups)
    if (group.size () >= min_credible_group_size)
      {
        Row row;
        for (uint64_t i = 0; i < min_credible_group_size; ++i)
          row.push_back (layout + group[i]);
        rows.push_back (std::move (row));
      }

  auto log = open_output (log_path);
  uint64_t needed = 2 * num_victims + 3;
  if (rows.size () < needed)
    {
      std::cout << "hammer reference=" << prefix << " skipped credible_rows="
                << rows.size () << " (need >= " << needed << ")" << std::endl;
      log << "skipped credible_rows=" << rows.size () << " needed=" << needed
          << '\n';
      return;
    }

  uint64_t max_row_id = rows.size () - 2 * (num_victims - 1) - 2;
  uint64_t min_row_id = 1;
  uint64_t positions = std::min (sweep_count, max_row_id - min_row_id + 1);
  positions = std::max (positions, uint64_t (1));
  uint64_t flips_found = 0;
  for (uint64_t attempt = 0; attempt < positions; ++attempt)
    {
      uint64_t row_id = positions == 1
          ? std::min (std::max (rows.size () / 2, uint64_t (1)), max_row_id)
          : min_row_id
                + (attempt * (max_row_id - min_row_id)) / (positions - 1);
      auto victims = get_sequential_victims (rows, row_id, num_victims);
      auto aggressors = get_aggressors (victims);
      std::cout << "hammer reference=" << prefix << " attempt=" << attempt + 1
                << "/" << positions << " credible_rows=" << rows.size ()
                << " victims=" << vector_str (victims)
                << " aggressors=" << vector_str (aggressors) << std::endl;

      set_rows (rows, victims, MEM_PAT::VICTIM_PAT, pattern_step);
      set_rows (rows, aggressors, MEM_PAT::AGGRES_PAT, pattern_step);
      evict_L2cache (layout);
      clear_L2cache_rows (rows, victims, pattern_step);

      /* Dummy hammer first, consistent with simple_hammer.cu, to absorb
         device kernel-launch startup overhead before the timed run. */
      start_simple_hammer (rows, aggressors, 1);
      uint64_t time
          = num_warp > 0
                ? start_multi_warp_hammer (rows, aggressors, hammer_iterations,
                                          num_warp, num_thread,
                                          aggressors.size (), delay, period)
                : start_simple_hammer (rows, aggressors, hammer_iterations);
      print_time (time);

      bool bitflips = verify_all_content (rows, victims, aggressors,
                                          pattern_step, MEM_PAT::VICTIM_PAT);
      std::cout << "hammer reference=" << prefix << " attempt=" << attempt + 1
                << " bitflips=" << (bitflips ? "yes" : "no")
                << " time_ns=" << time << std::endl;
      log << "attempt=" << attempt + 1 << "/" << positions
          << " credible_rows=" << rows.size ()
          << " victims=" << vector_str (victims)
          << " aggressors=" << vector_str (aggressors)
          << (num_warp > 0
                  ? " mode=multi_warp num_warp=" + std::to_string (num_warp)
                        + " num_thread=" + std::to_string (num_thread)
                        + " delay=" + std::to_string (delay)
                        + " period=" + std::to_string (period)
                  : " mode=simple")
          << " time_ns=" << time
          << " bitflips=" << (bitflips ? 1 : 0) << '\n';
      if (bitflips)
        {
          ++flips_found;
          if (stop_on_flip)
            break;
        }
    }
  std::cout << "hammer reference=" << prefix << " swept=" << positions
            << " flips_found=" << flips_found << std::endl;
  log << "swept=" << positions << " flips_found=" << flips_found << '\n';
}
}

#include "concurrent_row_pairs.cuh"
#include "rfm_set_probe.cuh"

int
main (int argc, char **argv)
{
  try
    {
      if (argc < 9 || argc > 21 || (argc > 17 && argc != 20 && argc != 21))
        {
          std::cerr << "usage: same_allocation_map SIZE RANGE ITERATIONS STEP "
                       "THRESHOLD MAX_BANKS DISCOVERY_RANGE OUTPUT_DIR "
                       "[HAMMER_ITERATIONS] [NUM_VICTIMS] [SWEEP_COUNT] "
                       "[STOP_ON_FLIP] [LOOKBACK] [PAIR_CHECK] "
                       "[BLOCK_GRANULARITY] [BLOCK_COUNT] "
                       "[CONCURRENT_ROWS CONCURRENT_SAMPLES CONCURRENT_REPEATS "
                       "[CONCURRENT_MAX_TRIAL_NS]]\n"
                       "  These same 4 trailing slots are reinterpreted as "
                       "NUM_WARP NUM_THREAD DELAY [PERIOD] when "
                       "HAMMER_ITERATIONS > 0 (concurrent row-pair timing "
                       "requires HAMMER_ITERATIONS == 0, so the two uses "
                       "never overlap):\n"
                       "  NUM_WARP / NUM_THREAD: warp and thread-per-warp "
                       "counts (1..32 each) for the multi-warp hammer kernel "
                       "(start_multi_warp_hammer), matching "
                       "src/hammer/gpu_hammer.cu's configuration instead of "
                       "the default single-threaded start_simple_hammer\n"
                       "  DELAY: busy-wait additions inserted every PERIOD "
                       "hammer rounds (refresh-sync delay, same semantics as "
                       "gpu_hammer's DELAY)\n"
                       "  PERIOD: hammer rounds between delay insertions "
                       "(default 1)\n"
                       "  CONCURRENT_ROWS: opt-in concurrent row-pair timing "
                       "(2..64 rows, step=256); samples 2..100000, repeats 3..100\n"
                       "  CONCURRENT_MAX_TRIAL_NS: 0 uses per-pair barriers "
                       "(default); 1 selects RFM_leakage.cu<<<2,1>>> mode; "
                       "100000..100000000 selects independently "
                       "running probe/stressor loops with a per-trial deadline\n"
                       "  BLOCK_GRANULARITY: if >0 (requires step=128), test "
                       "every offset x+k (k multiple of this value, <256) of "
                       "stable 256-byte blocks against the bank reference "
                       "(must conflict) and block start (must not conflict) "
                       "(default 0)\n"
                       "  BLOCK_COUNT: max stable blocks to test, evenly "
                       "spaced (default 64)\n"
                       "  LOOKBACK: how many most-recent row groups each "
                       "offset is compared against when grouping rows "
                       "(default 5)\n"
                       "  PAIR_CHECK: directly classify stable adjacent "
                       "128-byte address pairs twice (0 or 1, default 0)\n"
                       "  HAMMER_ITERATIONS: 0 or omitted disables hammering "
                       "(default 0)\n"
                       "  NUM_VICTIMS: double-sided-hammer victim row count, "
                       "only used if HAMMER_ITERATIONS > 0 (default 1)\n"
                       "  SWEEP_COUNT: distinct victim starting positions to "
                       "test per reference, evenly spaced across credible "
                       "rows (default 1)\n"
                       "  STOP_ON_FLIP: 1 to stop sweeping a reference's rows "
                       "once a bit flip is found, 0 to test all positions "
                       "(default 0)\n"
                       "  Environment RFM_SET_MAX_N=<n> (1..1024) enables the "
                       "same-bank RFM set probe after row grouping: one row is "
                       "the primary and up to n other rows of the bank are "
                       "loaded by n single-thread warps; the full set is then "
                       "reduced to a minimal triggering set. Tuning variables: "
                       "RFM_SET_N_LIST, RFM_SET_SAMPLES, RFM_SET_REPEATS, "
                       "RFM_SET_THRESHOLD, RFM_SET_MIN_SPIKES, "
                       "RFM_SET_SHIFT_PERCENT, RFM_SET_REDUCE, "
                       "RFM_SET_CONTROL, RFM_SET_SEED, RFM_SET_PRIMARY_ROW, "
                       "RFM_SET_MAX_LOADS, RFM_SET_PAUSE_MS, RFM_SET_SUBBANK_N "
                       "(cluster the bank's rows into this many candidate "
                       "sub-banks first and run the sweep once per cluster), "
                       "RFM_SET_HAMMER_VERIFY=1 (hammer+bit-flip-verify the "
                       "reduced set once it confirms, using it as the "
                       "aggressor rows and the primary row as victim), "
                       "RFM_SET_EXTEND=1 (test every other eligible row in "
                       "the bank against the reduced set to find more rows "
                       "sharing the primary's RFM/sub-bank group; see "
                       "RFM_SET_SUBBANK_*, RFM_SET_HAMMER_* and "
                       "RFM_SET_EXTEND_* in rfm_set_probe.cuh)\n";
          return 2;
        }
      uint64_t size = parse_number (argv[1], "size");
      uint64_t range = parse_number (argv[2], "range");
      uint64_t iterations = parse_number (argv[3], "iterations");
      uint64_t step = parse_number (argv[4], "step");
      uint64_t threshold = parse_number (argv[5], "threshold");
      uint64_t max_banks = parse_number (argv[6], "max banks");
      uint64_t discovery_range = parse_number (argv[7], "discovery range");
      uint64_t hammer_iterations
          = argc > 9 ? parse_number (argv[9], "hammer iterations") : 0;
      uint64_t num_victims
          = argc > 10 ? parse_number (argv[10], "victim count") : 1;
      uint64_t sweep_count
          = argc > 11 ? parse_number (argv[11], "sweep count") : 1;
      uint64_t stop_on_flip_raw
          = argc > 12 ? parse_number (argv[12], "stop on flip") : 0;
      uint64_t lookback
          = argc > 13 ? parse_number (argv[13], "lookback") : 5;
      uint64_t pair_check_raw
          = argc > 14 ? parse_number (argv[14], "pair check") : 0;
      uint64_t block_granularity
          = argc > 15 ? parse_number (argv[15], "block granularity") : 0;
      uint64_t block_count
          = argc > 16 ? parse_number (argv[16], "block count") : 64;
      /* Positions 17-20 are reinterpreted as NUM_WARP/NUM_THREAD/DELAY/
         PERIOD when hammering is enabled, and as the CONCURRENT_* group
         otherwise; the two uses are mutually exclusive since concurrent
         row-pair timing requires hammer_iterations == 0. */
      uint64_t num_warp = 0, num_thread = 0, delay = 0, period = 1;
      uint64_t concurrent_rows = 0, concurrent_samples = 0,
               concurrent_repeats = 0, concurrent_max_ns = 0;
      if (argc >= 20 && hammer_iterations > 0)
        {
          num_warp = parse_number (argv[17], "num warp");
          num_thread = parse_number (argv[18], "num thread");
          delay = parse_number (argv[19], "delay");
          period = argc == 21 ? parse_number (argv[20], "period") : 1;
          if (num_warp == 0 || num_warp > 32 || num_thread == 0
              || num_thread > 32 || period == 0)
            throw std::invalid_argument (
                "num warp and num thread must be 1..32, and period must be "
                ">= 1");
        }
      else if (argc >= 20)
        {
          concurrent_rows = parse_number (argv[17], "concurrent rows");
          concurrent_samples = parse_number (argv[18], "concurrent samples");
          concurrent_repeats = parse_number (argv[19], "concurrent repeats");
          concurrent_max_ns = argc == 21
              ? parse_number (argv[20], "concurrent max trial ns") : 0;
          if (concurrent_rows < 2 || concurrent_rows > 64
              || concurrent_samples < 2 || concurrent_samples > 100000
              || concurrent_repeats < 3 || concurrent_repeats > 100
              || step != 256)
            throw std::invalid_argument ("invalid concurrent configuration");
          if (concurrent_max_ns && concurrent_max_ns != 1
              && (concurrent_max_ns < 100000
                  || concurrent_max_ns > 100000000))
            throw std::invalid_argument (
                "concurrent max trial ns must be 0, 1 (rfm_leakage), or "
                "100000..100000000");
        }
      if (block_granularity > 128 || (block_granularity > 0 && step != 128)
          || block_count == 0)
        throw std::invalid_argument (
            "block granularity must be 0..128 and requires step=128; block "
            "count must be >= 1");
      if (lookback == 0)
        throw std::invalid_argument ("lookback must be >= 1");
      if (pair_check_raw > 1 || (pair_check_raw == 1 && step != 128))
        throw std::invalid_argument (
            "pair check must be 0 or 1, and requires step=128");
      bool pair_check = pair_check_raw != 0;
      if (stop_on_flip_raw > 1)
        throw std::invalid_argument ("stop on flip must be 0 or 1");
      bool stop_on_flip = stop_on_flip_raw != 0;
      if (size < 128 || size % 128 != 0 || range == 0 || range > size || iterations == 0
          || step < 128 || step % 128 != 0 || threshold == 0 || max_banks == 0
          || discovery_range == 0 || discovery_range > range
          || size > std::numeric_limits<uint64_t>::max () - step
          || iterations > std::numeric_limits<uint64_t>::max () / 16
          || (hammer_iterations > 0
              && (num_victims == 0
                  || num_victims > std::numeric_limits<uint64_t>::max () / 4
                  || sweep_count == 0)))
        throw std::invalid_argument ("invalid size, range, iterations, step, threshold, bank count, discovery range, hammer iterations, victim count, or sweep count");
      fs::path output (argv[8]);
      if (fs::exists (output) && !fs::is_empty (output))
        throw std::runtime_error ("output directory is not empty: " + output.string ());
      fs::create_directories (output);
      rfm_set::Config rfm_config = rfm_set::config_from_environment ();
      std::vector<rfm_set::BankRows> rfm_banks;
      re_gddr::ConflictProber probe (2, size, range, iterations, step);
      Experiment experiment (probe, range, step, threshold);
      uint64_t baseline = 0;
      for (int i = 0; i < 100000; ++i)
        baseline = experiment.self (0);
      std::cout << "one allocation, size=" << size << " range=" << range
                << " step=" << step << " threshold=" << threshold
                << " warmup_base_ns=" << baseline << std::endl;
      auto banks = experiment.discover (max_banks, discovery_range);
      if (banks.empty ())
        throw std::runtime_error ("no candidate bank with a confirmed conflict partner found");
      auto bank_file = open_output (output / "banks.txt");
      for (const auto &bank : banks)
        bank_file << bank.reference << '\t' << bank.partner << '\n';
      bank_file.close ();
      for (size_t i = 0; i < banks.size (); ++i)
        for (size_t j = i + 1; j < banks.size (); ++j)
          std::cout << "cross_reference=" << banks[i].reference << ","
                    << banks[j].reference << " result="
                    << relation_name (experiment.classify (
                           banks[i].reference, banks[j].reference))
                    << " (not an independently verified negative control)"
                    << std::endl;
      for (const auto &bank : banks)
        {
          std::string prefix = std::to_string (bank.reference);
          auto first = experiment.scan (bank.reference, 1);
          auto second = experiment.scan (bank.reference, 2);
          write_offsets (output / ("conf_" + prefix + "_run1.txt"), first);
          write_offsets (output / ("conf_" + prefix + "_run2.txt"), second);
          uint64_t pair_check_no_conflict = 0, pair_check_conflict = 0,
                   pair_check_uncertain = 0;
          if (pair_check)
            {
              std::vector<uint64_t> stable;
              std::set_intersection (first.begin (), first.end (), second.begin (),
                                     second.end (), std::back_inserter (stable));
              auto pair_file
                  = open_output (output / ("adjacent_pairs_" + prefix + ".txt"));
              for (uint64_t offset : stable)
                {
                  if (offset % 256 != 0
                      || offset > std::numeric_limits<uint64_t>::max () - 128)
                    continue;
                  uint64_t adjacent = offset + 128;
                  if (!std::binary_search (stable.begin (), stable.end (), adjacent))
                    continue;
                  Relation first_check = experiment.classify (offset, adjacent);
                  Relation second_check = experiment.classify (offset, adjacent);
                  pair_file << offset << '\t' << adjacent << '\t'
                            << relation_name (first_check) << '\t'
                            << relation_name (second_check) << '\n';
                  if (first_check == Relation::no_conflict
                      && second_check == Relation::no_conflict)
                    ++pair_check_no_conflict;
                  else if (first_check == Relation::conflict
                           && second_check == Relation::conflict)
                    ++pair_check_conflict;
                  else
                    ++pair_check_uncertain;
                }
              std::cout << "adjacent_pair_check reference=" << bank.reference
                        << " same_row_both_runs=" << pair_check_no_conflict
                        << " different_row_both_runs=" << pair_check_conflict
                        << " unstable_or_uncertain=" << pair_check_uncertain
                        << " output=adjacent_pairs_" << prefix << ".txt"
                        << std::endl;
            }
          if (block_granularity > 0)
        {
          std::vector<uint64_t> stable, blocks;
          std::set_intersection (first.begin (), first.end (), second.begin (),
                                 second.end (), std::back_inserter (stable));
          for (uint64_t offset : stable)
            if (offset % 256 == 0
                && std::binary_search (stable.begin (), stable.end (),
                                       offset + 128))
              blocks.push_back (offset);
          size_t tested = std::min<size_t> (block_count, blocks.size ());
          auto block_file
              = open_output (output / ("block_bytes_" + prefix + ".txt"));
          uint64_t fully_ok = 0, probes = 0, probe_ok = 0;
          for (size_t n = 0; n < tested; ++n)
            {
              uint64_t x = blocks[tested == 1
                                      ? 0
                                      : n * (blocks.size () - 1) / (tested - 1)];
              uint64_t ok = 0, bad = 0;
              std::string failures;
              for (uint64_t k = 0; k < 256; k += block_granularity)
                {
                  uint64_t address = x + k;
                  Relation bank_rel = address == bank.reference
                      ? Relation::conflict
                      : experiment.classify (bank.reference, address);
                  Relation row_rel = experiment.classify (x, address);
                  ++probes;
                  if (bank_rel == Relation::conflict
                      && row_rel == Relation::no_conflict)
                    {
                      ++ok;
                      ++probe_ok;
                    }
                  else
                    {
                      ++bad;
                      failures += " +" + std::to_string (k) + ":"
                                  + relation_name (bank_rel) + "/"
                                  + relation_name (row_rel);
                    }
                }
              if (bad == 0)
                ++fully_ok;
              block_file << x << "\tok=" << ok << "\tbad=" << bad << failures
                         << '\n';
            }
          std::cout << "block_byte_check reference=" << bank.reference
                    << " granularity=" << block_granularity
                    << " blocks_tested=" << tested
                    << " blocks_fully_consistent=" << fully_ok
                    << " offsets_tested=" << probes
                    << " offsets_consistent=" << probe_ok
                    << " output=block_bytes_" << prefix << ".txt" << std::endl;
        }
      size_t intersection = 0;
          for (uint64_t value : first)
            if (std::binary_search (second.begin (), second.end (), value))
              ++intersection;
          size_t union_size = first.size () + second.size () - intersection;
          std::cout << "reference=" << bank.reference << " intersection="
                    << intersection << " union=" << union_size << " jaccard=";
          if (union_size)
            std::cout << static_cast<double> (intersection) / union_size;
          else
            std::cout << "undefined";
          std::cout << " partner_retest="
                    << relation_name (
                           experiment.classify (bank.reference, bank.partner))
                    << std::endl;
          if (first.empty ())
            throw std::runtime_error ("empty conflict set for reference " + prefix);
          auto groups = experiment.rows (first, output / ("rows_" + prefix + ".txt"),
                                         output / ("uncertain_" + prefix + ".txt"),
                                         lookback);
          if (rfm_config.enabled)
            rfm_banks.push_back ({ prefix, groups });
          if (concurrent_rows)
            concurrent_pairs::run(probe.get_addr_layout(), groups, step,
                                  concurrent_rows, concurrent_samples,
                                  concurrent_repeats, output / ("concurrent_" + prefix),
                                  concurrent_max_ns);
          if (hammer_iterations > 0)
            hammer_bank (prefix, groups, probe.get_addr_layout (), step,
                        hammer_iterations, num_victims, sweep_count,
                        stop_on_flip, output / ("hammer_" + prefix + ".txt"),
                        num_warp, num_thread, delay, period);
        }
      if (rfm_config.enabled)
        rfm_set::run_all (rfm_banks, probe.get_addr_layout (), step, output,
                          rfm_config);
      std::cout << "complete; outputs: " << output.string () << std::endl;
      return 0;
    }
  catch (const std::exception &error)
    {
      std::cerr << "same_allocation_map: " << error.what () << '\n';
      return 1;
    }
}
