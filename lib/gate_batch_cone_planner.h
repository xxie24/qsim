// Copyright 2026 Google LLC. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     https://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Choosing a tile for the next gate batch
//
// Which logical qubits must be in the tile to reach a particular gate?
// Include its targets and the targets of all its pending prerequisites.
// This set is the gate's backward causal cone, represented as a qubit mask.
// A control can carry a dependency even when it stays outside the tile.
//
// 1. Compute backward cones in a forward pass
//
// Suppose q0 occupies a fixed SIMD lane and q1..q4 occupy four remap slots.
// Omit q0 from the sets below. A through F are two-target iSWAP gates.
// G is a Hadamard. Read the gates in pending order from A to G.
//
//   Gate   Targets    Earlier gates on those wires    Cone
//     A     1,2                  -                    {1,2}
//     B     3,4                  -                    {3,4}
//     C     2,5                  A                    {1,2,5}
//     D     1,5                  A,C                  {1,2,5}
//     E     4,6                  B                    {3,4,6}
//     F     2,3                  C,B                  {1,2,3,4,5}
//     G     7                    -                    {7}
//
//   A --q2--> C --q2--+             G
//   |         |       |
//   q1        q5      +--> F
//   |         |       |
//   +-------> D       |
//                     |
//   B -----------q3---+
//   |
//   +--q4---> E
//
// C inherits q1 from A through q2. F joins the histories on q2 and q3,
// so reaching F requires five slots even though F has only two targets.
// Propagate every gate's history, including cones too large for this batch.
//
// Two diagonal gates on the same wire may pass each other. Keep their
// requirements separate from the last non-diagonal gate's history.
//
//   Pending gates      CZ(1,2)     CZ(1,3)     H(1)
//   Required targets    {1,2}       {1,3}     {1,2,3}
//
// The second CZ can run without the first. The Hadamard must wait for both.
//
// 2. Choose and pack a tile
//
// Remove duplicate cones and those contained in a larger feasible cone.
// Each remaining cone is maximal and can serve as a starting tile.
//
//   Seed        Runnable gates     Free slots
//   {1,2,5}         A C D              1
//   {3,4,6}         B E                1
//   {7}             G                  3
//
// Score the work each tile can run, rewarding multi-target gates and
// charging for qubits that must move into the tile. Starting with the
// highest-ranked seed, try adding other cones in rank order.
//
//   {1,2,5} + {3,4,6}  ->  six slots, skip
//   {1,2,5} + {7}      ->  four slots, run A C D G
//
// Try several seeds and keep the best score seen. In this example B can
// wait because it shares no wires with A, C, D or G. After the runner
// retires those gates, the next batch fits B, E and F on {2,3,4,6}.
//
// 3. Reading guide
//
//   PlanNextGateBatch
//     CompactGates         encode pending targets and all touched qubits
//     CollectMaximalCones propagate histories and prune candidate tiles
//     RankCones            score the gates each candidate can run
//     SelectPackedTile     merge compatible cones and rescore
//     BuildPlan            emit pending gate indices in execution order
//
// EvaluateTile and BuildPlan share ForEachRunnableGate so the score and
// the final plan use the same rules for passing deferred gates.

#ifndef GATE_BATCH_CONE_PLANNER_H_
#define GATE_BATCH_CONE_PLANNER_H_

#include <algorithm>
#include <array>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "gate_batch_pending_gates.h"
#include "gate_batch_types.h"
#include "qubit_layout.h"

namespace qsim {
namespace gate_batch_internal {

inline unsigned PopCount(uint64_t mask) {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<unsigned>(__builtin_popcountll(mask));
#else
  unsigned count = 0;
  for (; mask != 0; mask &= mask - 1) ++count;
  return count;
#endif
}

inline unsigned LowestSetBit(uint64_t mask) {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<unsigned>(__builtin_ctzll(mask));
#else
  unsigned index = 0;
  while ((mask & 1ULL) == 0) {
    mask >>= 1;
    ++index;
  }
  return index;
#endif
}

// Plans one tile batch by computing each pending gate's backward causal cone,
// keeping maximal cones that fit the remap slots, packing remaining free slots
// with compatible cones, and selecting the highest-scoring tile.
template <typename FP>
class ConeGateBatchPlanner {
 public:
  using PendingGateList = gate_batch_internal::PendingGateList<FP>;

  ConeGateBatchPlanner(
      const QubitZones& zones, const PendingGateList& pending_gates,
      const QubitLayout& layout, unsigned max_lookahead_seeds)
      : zones_(zones),
        pending_gates_(pending_gates),
        layout_(layout),
        max_lookahead_seeds_(max_lookahead_seeds) {}

  GateBatchPlan PlanNextGateBatch() const {
    const auto gates = CompactGates();
    if (gates.empty()) return GateBatchPlan(zones_.num_qubits);

    const uint64_t lane_mask = PhysicalRangeMask(0, zones_.lane_qubits);
    const uint64_t in_tile_mask = PhysicalRangeMask(0, zones_.tile_qubits);
    const auto maximal_cones = CollectMaximalCones(gates, lane_mask);
    if (maximal_cones.empty()) return GateBatchPlan(zones_.num_qubits);

    auto ranked = RankCones(gates, maximal_cones, in_tile_mask);
    if (ranked.empty()) return GateBatchPlan(zones_.num_qubits);

    const uint64_t best_mask =
        SelectPackedTile(gates, ranked, lane_mask, in_tile_mask);
    return BuildPlan(gates, best_mask);
  }

 private:
  static constexpr unsigned kMaxBitmaskQubits =
      std::numeric_limits<uint64_t>::digits;

  struct CompactGate {
    std::size_t pending_index;
    uint64_t target_mask;
    uint64_t all_mask;
    bool is_diagonal;
    bool is_multi_target;
  };

  struct TileEval {
    unsigned num_gates = 0;
    unsigned num_multi_target = 0;
  };

  struct RankedCone {
    double score;
    uint64_t mask;
  };

  uint64_t PhysicalRangeMask(unsigned begin, unsigned end) const {
    uint64_t mask = 0;
    for (unsigned p = begin; p < end; ++p) {
      mask |= uint64_t{1} << layout_.LogicalQubitAt(p);
    }
    return mask;
  }

  std::vector<CompactGate> CompactGates() const {
    std::vector<CompactGate> gates;
    gates.reserve(pending_gates_.Size());
    for (const auto* g = pending_gates_.NextPending(); g != nullptr;
         g = pending_gates_.NextPending(g)) {
      uint64_t tmask = 0;
      uint64_t amask = 0;
      for (unsigned q : g->TargetQubits()) tmask |= uint64_t{1} << q;
      for (unsigned q : g->Qubits()) amask |= uint64_t{1} << q;
      gates.push_back({g->index, tmask, amask, g->is_diagonal,
                       g->TargetQubits().size() >= 2});
    }
    return gates;
  }

  // Propagates each qubit's causal-past target bitmask in one linear pass and
  // returns unique maximal tiles that fit within `NumRemapSlots()`.
  std::vector<uint64_t> CollectMaximalCones(
      const std::vector<CompactGate>& gates, uint64_t lane_mask) const {
    const unsigned cap = zones_.NumRemapSlots();
    std::array<uint64_t, kMaxBitmaskQubits> nd_cone{};
    std::array<uint64_t, kMaxBitmaskQubits> diag_cone{};
    std::vector<uint64_t> cones;
    cones.reserve(128);

    for (const CompactGate& g : gates) {
      uint64_t cone = g.target_mask;
      for (uint64_t x = g.all_mask; x != 0; x &= x - 1) {
        const unsigned q = LowestSetBit(x);
        cone |= nd_cone[q];
        if (!g.is_diagonal) cone |= diag_cone[q];
      }
      if (g.is_diagonal) {
        for (uint64_t x = g.all_mask; x != 0; x &= x - 1) {
          diag_cone[LowestSetBit(x)] |= cone;
        }
      } else {
        for (uint64_t x = g.all_mask; x != 0; x &= x - 1) {
          const unsigned q = LowestSetBit(x);
          nd_cone[q] = cone;
          diag_cone[q] = 0;
        }
      }
      const uint64_t tile = lane_mask | cone;
      if (PopCount(tile & ~lane_mask) <= cap) cones.push_back(tile);
    }
    if (cones.empty()) return {};

    std::sort(cones.begin(), cones.end());
    cones.erase(std::unique(cones.begin(), cones.end()), cones.end());
    std::sort(cones.begin(), cones.end(), [](uint64_t a, uint64_t b) {
      const unsigned pa = PopCount(a);
      const unsigned pb = PopCount(b);
      return pa != pb ? pa > pb : a < b;
    });

    std::vector<uint64_t> maximal;
    maximal.reserve(cones.size());
    for (uint64_t c : cones) {
      const bool is_subset = std::any_of(
          maximal.begin(), maximal.end(),
          [c](uint64_t big) { return (c & big) == c; });
      if (!is_subset) maximal.push_back(c);
    }
    return maximal;
  }

  template <typename Callback>
  static void ForEachRunnableGate(const std::vector<CompactGate>& gates,
                                  uint64_t tile_mask, Callback&& on_run) {
    uint64_t diag_blocked = 0;
    uint64_t nd_blocked = 0;
    for (const CompactGate& g : gates) {
      const uint64_t blocked =
          g.is_diagonal ? nd_blocked : (nd_blocked | diag_blocked);
      if ((g.all_mask & blocked) == 0 && (g.target_mask & ~tile_mask) == 0) {
        on_run(g);
        continue;
      }
      if (g.is_diagonal) {
        diag_blocked |= g.all_mask;
      } else {
        nd_blocked |= g.all_mask;
        if (tile_mask != 0 && (nd_blocked & tile_mask) == tile_mask) break;
      }
    }
  }

  static TileEval EvaluateTile(
      const std::vector<CompactGate>& gates, uint64_t tile_mask) {
    TileEval eval;
    ForEachRunnableGate(gates, tile_mask, [&](const CompactGate& g) {
      ++eval.num_gates;
      if (g.is_multi_target) ++eval.num_multi_target;
    });
    return eval;
  }

  static double ScoreTile(
      const TileEval& eval, uint64_t tile_mask, uint64_t in_tile_mask) {
    const unsigned swaps = PopCount(tile_mask & ~in_tile_mask);
    const double swap_cost = swaps == 0 ? 0.0 : (0.5 + swaps / 16.0);
    return eval.num_multi_target * 4.0 + eval.num_gates * 0.25 - swap_cost;
  }

  static std::vector<RankedCone> RankCones(
      const std::vector<CompactGate>& gates,
      const std::vector<uint64_t>& cones, uint64_t in_tile_mask) {
    std::vector<RankedCone> ranked;
    ranked.reserve(cones.size());
    for (uint64_t mask : cones) {
      const TileEval eval = EvaluateTile(gates, mask);
      if (eval.num_gates == 0) continue;
      ranked.push_back({ScoreTile(eval, mask, in_tile_mask), mask});
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const RankedCone& a, const RankedCone& b) {
                return a.score != b.score ? a.score > b.score : a.mask < b.mask;
              });
    return ranked;
  }

  uint64_t SelectPackedTile(
      const std::vector<CompactGate>& gates,
      const std::vector<RankedCone>& ranked, uint64_t lane_mask,
      uint64_t in_tile_mask) const {
    const unsigned cap = zones_.NumRemapSlots();
    const unsigned limit = std::min<unsigned>(
        std::max<unsigned>(1u, max_lookahead_seeds_), ranked.size());

    uint64_t best_mask = ranked[0].mask;
    double best_score = ranked[0].score;
    for (unsigned i = 0; i < limit; ++i) {
      uint64_t tile = ranked[i].mask;
      if (PopCount(tile & ~lane_mask) < cap) {
        for (const RankedCone& other : ranked) {
          const uint64_t merged = tile | other.mask;
          if (PopCount(merged & ~lane_mask) <= cap) tile = merged;
        }
      }
      const double score =
          tile == ranked[i].mask
              ? ranked[i].score
              : ScoreTile(EvaluateTile(gates, tile), tile, in_tile_mask);
      if (score > best_score) {
        best_score = score;
        best_mask = tile;
      }
    }
    return best_mask;
  }

  GateBatchPlan BuildPlan(
      const std::vector<CompactGate>& gates, uint64_t tile_mask) const {
    GateBatchPlan plan(zones_.num_qubits);
    ForEachRunnableGate(gates, tile_mask, [&](const CompactGate& g) {
      plan.AddGate(g.pending_index,
                   pending_gates_[g.pending_index].TargetQubits());
    });
    return plan;
  }

  const QubitZones zones_;
  const PendingGateList& pending_gates_;
  const QubitLayout& layout_;
  unsigned max_lookahead_seeds_;
};

}  // namespace gate_batch_internal
}  // namespace qsim

#endif  // GATE_BATCH_CONE_PLANNER_H_
