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
//     CollectFeasibleCones propagate histories and collect tiles that fit
//     KeepMaximalCones     remove duplicates and subsets
//     RankCones            score the gates each candidate can run
//     SelectPackedTile     compare packed tiles with the best seed
//       PackTile           merge compatible cones in rank order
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

// Bit q represents logical qubit q, independent of its physical position.
using QubitMask = std::uint64_t;

inline unsigned PopCount(QubitMask mask) {
#if defined(__GNUC__) || defined(__clang__)
  return static_cast<unsigned>(__builtin_popcountll(mask));
#else
  unsigned count = 0;
  for (; mask != 0; mask &= mask - 1) ++count;
  return count;
#endif
}

inline unsigned LowestSetBit(QubitMask mask) {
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

template <typename Callback>
inline void ForEachQubit(QubitMask mask, Callback&& visit) {
  while (mask != 0) {
    visit(LowestSetBit(mask));
    mask &= mask - 1;
  }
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

    const auto constraints = CurrentTileConstraints();
    auto cones = CollectFeasibleCones(gates, constraints);
    const auto maximal_cones = KeepMaximalCones(std::move(cones));
    if (maximal_cones.empty()) return GateBatchPlan(zones_.num_qubits);

    const auto ranked = RankCones(gates, maximal_cones, constraints);
    if (ranked.empty()) return GateBatchPlan(zones_.num_qubits);

    const auto best_mask = SelectPackedTile(gates, ranked, constraints);
    return BuildPlan(gates, best_mask);
  }

 private:
  static constexpr unsigned kMaxBitmaskQubits =
      std::numeric_limits<QubitMask>::digits;

  struct CompactGate {
    std::size_t pending_index;
    QubitMask target_mask;
    QubitMask all_mask;
    bool is_diagonal;
    bool is_multi_target;

    bool TargetsFit(QubitMask tile) const {
      return (target_mask & ~tile) == 0;
    }
  };

  struct TileConstraints {
    QubitMask lanes;     // Fixed SIMD qubits occupy no remap slots.
    QubitMask resident;  // All qubits currently in the tile, including lanes.
    unsigned remap_slots;

    unsigned RequiredSlots(QubitMask targets) const {
      return PopCount(targets & ~lanes);
    }

    bool Fits(QubitMask targets) const {
      return RequiredSlots(targets) <= remap_slots;
    }

    bool HasFreeSlots(QubitMask targets) const {
      return RequiredSlots(targets) < remap_slots;
    }

    unsigned NumSwaps(QubitMask targets) const {
      return PopCount(targets & ~resident);
    }
  };

  struct TileEval {
    unsigned num_gates = 0;
    unsigned num_multi_target = 0;
  };

  struct ScoredTile {
    double score;
    QubitMask mask;
  };

  TileConstraints CurrentTileConstraints() const {
    QubitMask lanes = 0;
    QubitMask resident = 0;
    for (unsigned p = 0; p < zones_.tile_qubits; ++p) {
      const QubitMask bit = QubitMask{1} << layout_.LogicalQubitAt(p);
      resident |= bit;
      if (p < zones_.lane_qubits) lanes |= bit;
    }
    return {lanes, resident, zones_.NumRemapSlots()};
  }

  std::vector<CompactGate> CompactGates() const {
    std::vector<CompactGate> gates;
    gates.reserve(pending_gates_.Size());
    for (const auto* g = pending_gates_.NextPending(); g != nullptr;
         g = pending_gates_.NextPending(g)) {
      QubitMask tmask = 0;
      QubitMask amask = 0;
      for (unsigned q : g->TargetQubits()) tmask |= QubitMask{1} << q;
      for (unsigned q : g->Qubits()) amask |= QubitMask{1} << q;
      gates.push_back({g->index, tmask, amask, g->is_diagonal,
                       g->TargetQubits().size() >= 2});
    }
    return gates;
  }

  // On one wire, a diagonal gate can pass the diagonal gates since the
  // last non-diagonal gate. A non-diagonal gate must wait for both histories.
  struct CausalHistory {
    QubitMask non_diagonal = 0;
    QubitMask diagonal = 0;

    QubitMask RequiredTargets(bool is_diagonal) const {
      return is_diagonal ? non_diagonal : non_diagonal | diagonal;
    }

    void Record(QubitMask cone, bool is_diagonal) {
      if (is_diagonal) {
        diagonal |= cone;
      } else {
        // The new cone already includes all earlier diagonal requirements.
        non_diagonal = cone;
        diagonal = 0;
      }
    }
  };

  struct CausalCones {
    std::array<CausalHistory, kMaxBitmaskQubits> history{};

    QubitMask Advance(const CompactGate& gate) {
      // Read every touched wire before publishing the complete cone to each.
      QubitMask cone = gate.target_mask;
      ForEachQubit(gate.all_mask, [&](unsigned q) {
        cone |= history[q].RequiredTargets(gate.is_diagonal);
      });
      ForEachQubit(gate.all_mask, [&](unsigned q) {
        history[q].Record(cone, gate.is_diagonal);
      });
      return cone;
    }
  };

  static std::vector<QubitMask> CollectFeasibleCones(
      const std::vector<CompactGate>& gates,
      const TileConstraints& constraints) {
    CausalCones cones;
    std::vector<QubitMask> candidates;
    candidates.reserve(128);

    for (const auto& gate : gates) {
      // Even a cone that exceeds capacity constrains later gates.
      const auto cone = cones.Advance(gate);
      if (constraints.Fits(cone)) {
        candidates.push_back(constraints.lanes | cone);
      }
    }
    return candidates;
  }

  static std::vector<QubitMask> KeepMaximalCones(std::vector<QubitMask> cones) {
    if (cones.empty()) return {};

    // Remove duplicates, then visit larger cones before their subsets.
    std::sort(cones.begin(), cones.end());
    cones.erase(std::unique(cones.begin(), cones.end()), cones.end());
    std::sort(cones.begin(), cones.end(), [](QubitMask a, QubitMask b) {
      const unsigned pa = PopCount(a);
      const unsigned pb = PopCount(b);
      return pa != pb ? pa > pb : a < b;
    });

    std::vector<QubitMask> maximal;
    maximal.reserve(cones.size());
    for (QubitMask cone : cones) {
      const bool is_subset = std::any_of(
          maximal.begin(), maximal.end(),
          [cone](QubitMask larger) { return (cone & larger) == cone; });
      if (!is_subset) maximal.push_back(cone);
    }
    return maximal;
  }

  // A deferred gate blocks later gates on its targets and controls.
  // Diagonal gates can pass other deferred diagonal gates.
  struct BlockedQubits {
    QubitMask non_diagonal = 0;
    QubitMask diagonal = 0;

    bool IsBlocked(const CompactGate& gate) const {
      const QubitMask blocked =
          gate.is_diagonal ? non_diagonal : (non_diagonal | diagonal);
      return (gate.all_mask & blocked) != 0;
    }

    void MarkBlocked(const CompactGate& gate) {
      if (gate.is_diagonal) {
        diagonal |= gate.all_mask;
      } else {
        non_diagonal |= gate.all_mask;
      }
    }

    bool BlocksEntireTile(QubitMask tile) const {
      return tile != 0 && (non_diagonal & tile) == tile;
    }
  };

  template <typename Callback>
  static void ForEachRunnableGate(const std::vector<CompactGate>& gates,
                                  QubitMask tile, Callback&& on_run) {
    BlockedQubits blocked;
    for (const auto& gate : gates) {
      if (gate.TargetsFit(tile) && !blocked.IsBlocked(gate)) {
        on_run(gate);
        continue;
      }

      blocked.MarkBlocked(gate);
      if (blocked.BlocksEntireTile(tile)) break;
    }
  }

  static TileEval EvaluateTile(
      const std::vector<CompactGate>& gates, QubitMask tile_mask) {
    TileEval eval;
    ForEachRunnableGate(gates, tile_mask, [&](const CompactGate& g) {
      ++eval.num_gates;
      if (g.is_multi_target) ++eval.num_multi_target;
    });
    return eval;
  }

  struct TileScoring {
    static constexpr double kGateWeight = 0.25;
    static constexpr double kMultiTargetBonus = 4.0;
    static constexpr double kRemapCost = 0.5;
    static constexpr double kSwapCost = 1.0 / 16;

    static double Score(const TileEval& eval, unsigned swaps) {
      const double work = eval.num_gates * kGateWeight +
                          eval.num_multi_target * kMultiTargetBonus;

      // One remap pass can exchange several pairs of qubits.
      const double cost = swaps == 0 ? 0.0 : kRemapCost + swaps * kSwapCost;
      return work - cost;
    }
  };

  static std::vector<ScoredTile> RankCones(
      const std::vector<CompactGate>& gates,
      const std::vector<QubitMask>& cones, const TileConstraints& constraints) {
    std::vector<ScoredTile> ranked;
    ranked.reserve(cones.size());
    for (QubitMask mask : cones) {
      const TileEval eval = EvaluateTile(gates, mask);
      if (eval.num_gates == 0) continue;
      const double score = TileScoring::Score(eval, constraints.NumSwaps(mask));
      ranked.push_back({score, mask});
    }
    std::sort(ranked.begin(), ranked.end(),
              [](const ScoredTile& a, const ScoredTile& b) {
                return a.score != b.score ? a.score > b.score : a.mask < b.mask;
              });
    return ranked;
  }

  static QubitMask PackTile(
      QubitMask seed, const std::vector<ScoredTile>& ranked,
      const TileConstraints& constraints) {
    QubitMask tile = seed;
    if (!constraints.HasFreeSlots(tile)) return tile;

    for (const auto& cone : ranked) {
      const QubitMask merged = tile | cone.mask;
      if (constraints.Fits(merged)) tile = merged;
    }
    return tile;
  }

  QubitMask SelectPackedTile(
      const std::vector<CompactGate>& gates,
      const std::vector<ScoredTile>& ranked,
      const TileConstraints& constraints) const {
    const unsigned limit = std::min<unsigned>(
        std::max<unsigned>(1u, max_lookahead_seeds_), ranked.size());

    // Keep the best unpacked seed in case extra swaps outweigh added work.
    ScoredTile best = ranked.front();
    for (unsigned i = 0; i < limit; ++i) {
      const auto& seed = ranked[i];
      const auto tile = PackTile(seed.mask, ranked, constraints);
      const double score =
          tile == seed.mask
              ? seed.score
              : TileScoring::Score(EvaluateTile(gates, tile),
                                   constraints.NumSwaps(tile));
      if (score > best.score) best = {score, tile};
    }
    return best.mask;
  }

  GateBatchPlan BuildPlan(
      const std::vector<CompactGate>& gates, QubitMask tile_mask) const {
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
