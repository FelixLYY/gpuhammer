// Host-only unit test for rfm_set::reduce_set (no GPU needed).
//   g++ -std=c++17 -I. test_rfm_set_reduce.cpp -o /tmp/test_rfm_set_reduce
#include "rfm_set_reduce.hpp"

#include <cstdio>
#include <numeric>
#include <set>

static int failures = 0;
#define CHECK(condition)                                                  \
  do {                                                                    \
    if (!(condition)) {                                                   \
      std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #condition);   \
      ++failures;                                                         \
    }                                                                     \
  } while (0)

static std::vector<size_t> iota_set(size_t n) {
  std::vector<size_t> v(n);
  std::iota(v.begin(), v.end(), 0);
  return v;
}

int main() {
  // Specific elements are required: the result must be exactly those.
  {
    std::set<size_t> needed = {3, 7, 12};
    size_t calls = 0;
    auto triggers = [&](const std::vector<size_t> &s) {
      ++calls;
      std::set<size_t> have(s.begin(), s.end());
      for (size_t n : needed)
        if (!have.count(n)) return false;
      return true;
    };
    std::vector<rfm_set::ReductionStep> log;
    auto result = rfm_set::reduce_set(iota_set(32), triggers, &log);
    CHECK((result == std::vector<size_t>{3, 7, 12}));
    CHECK(calls < 32 * 2);  // chunking must beat testing every pair of elements
    CHECK(!log.empty());
    size_t executed = 0;
    for (const auto &step : log) executed += step.executed;
    CHECK(executed == calls);
  }
  // Any K elements suffice (count threshold): the result has exactly K.
  for (size_t k : {1, 2, 5, 8}) {
    auto triggers = [&](const std::vector<size_t> &s) { return s.size() >= k; };
    auto result = rfm_set::reduce_set(iota_set(20), triggers);
    CHECK(result.size() == k);
  }
  // Nothing can be removed.
  {
    auto triggers = [](const std::vector<size_t> &s) { return s.size() == 6; };
    CHECK(rfm_set::reduce_set(iota_set(6), triggers).size() == 6);
  }
  // Single element, and the empty set is never passed to the predicate.
  {
    bool saw_empty = false;
    auto triggers = [&](const std::vector<size_t> &s) {
      if (s.empty()) saw_empty = true;
      return !s.empty();
    };
    CHECK(rfm_set::reduce_set(iota_set(1), triggers).size() == 1);
    CHECK(rfm_set::reduce_set(iota_set(9), triggers).size() == 1);
    CHECK(!saw_empty);
    CHECK(rfm_set::reduce_set({}, triggers).empty());
  }
  // The result is 1-minimal for a monotone predicate.
  {
    std::set<size_t> group_a = {1, 2}, group_b = {10, 11, 12};
    auto triggers = [&](const std::vector<size_t> &s) {
      std::set<size_t> have(s.begin(), s.end());
      size_t a = 0, b = 0;
      for (size_t x : group_a) a += have.count(x);
      for (size_t x : group_b) b += have.count(x);
      return a >= 1 && b >= 2;
    };
    auto result = rfm_set::reduce_set(iota_set(16), triggers);
    CHECK(triggers(result));
    for (size_t i = 0; i < result.size(); ++i) {
      auto smaller = result;
      smaller.erase(smaller.begin() + i);
      CHECK(!triggers(smaller));
    }
    CHECK(result.size() == 3);
  }
  std::printf(failures ? "FAILED\n" : "OK\n");
  return failures ? 1 : 0;
}
