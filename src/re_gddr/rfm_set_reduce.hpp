#pragma once

#include <algorithm>
#include <cstddef>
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

}  // namespace rfm_set
