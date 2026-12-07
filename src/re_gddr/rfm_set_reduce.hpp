#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

namespace rfm_set {

struct ReductionStep {
  size_t chunk;                 // elements removed together in this attempt
  std::vector<size_t> removed;  // the elements tentatively removed
  size_t size_after;            // size of the candidate set that was tested
  bool executed;                // false if the candidate was empty (never tested)
  bool accepted;                // true if the removal was kept
};

// Greedy chunked reduction of `set` to a smaller set that still satisfies
// `triggers`. Starts by trying to drop half of the set at once and halves the
// chunk down to single elements, so a one-element-at-a-time pass is always the
// last pass.
//
// Assumes triggering is monotone (adding elements never stops a trigger). Under
// that assumption an element kept at any point is still required in every
// smaller set, so the result is 1-minimal: removing any single remaining
// element no longer triggers. The empty set is never tested; the caller must
// verify separately that the unloaded baseline does not trigger.
inline std::vector<size_t> reduce_set(
    std::vector<size_t> set,
    const std::function<bool(const std::vector<size_t> &)> &triggers,
    std::vector<ReductionStep> *log = nullptr) {
  size_t chunk = set.size() > 1 ? set.size() / 2 : 1;
  while (!set.empty()) {
    for (size_t i = 0; i < set.size();) {
      size_t end = std::min(set.size(), i + chunk);
      std::vector<size_t> candidate(set.begin(), set.begin() + i);
      candidate.insert(candidate.end(), set.begin() + end, set.end());
      bool executed = !candidate.empty();
      bool accepted = executed && triggers(candidate);
      if (log)
        log->push_back({chunk,
                        std::vector<size_t>(set.begin() + i, set.begin() + end),
                        candidate.size(), executed, accepted});
      if (accepted)
        set = std::move(candidate);
      else
        i = end;
    }
    if (chunk == 1) break;
    chunk /= 2;
  }
  return set;
}

// Idle-cycle values for the idle sweep: 0 (the reference), then start, 2*start,
// ... below max, then max itself.
inline std::vector<uint64_t> idle_sweep_values(uint64_t start, uint64_t max) {
  std::vector<uint64_t> values = {0};
  for (uint64_t value = std::max<uint64_t>(start, 1); value < max; value *= 2)
    values.push_back(value);
  if (max) values.push_back(max);
  return values;
}

struct IdleCutoff {
  uint64_t last_triggering;  // largest tested idle value that still triggers
  uint64_t first_clear;      // smallest tested idle value that no longer triggers
};

// Bisects (last_triggering, first_clear) for at most `steps` tests, assuming a
// trigger at `last_triggering` and none at `first_clear` and that triggering
// does not come back as the idle time grows. The bounds are never re-tested.
inline IdleCutoff refine_idle_cutoff(
    uint64_t last_triggering, uint64_t first_clear, unsigned steps,
    const std::function<bool(uint64_t)> &triggers) {
  for (unsigned step = 0; step < steps && first_clear - last_triggering > 1; ++step) {
    uint64_t middle = last_triggering + (first_clear - last_triggering) / 2;
    if (triggers(middle))
      last_triggering = middle;
    else
      first_clear = middle;
  }
  return {last_triggering, first_clear};
}

}  // namespace rfm_set
