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

// A gate's backward causal cone contains its targets and the targets of
// its pending prerequisites. A control can carry a dependency even when
// it stays outside the tile. See docs/gate_batch.md for a worked example.

#ifndef GATE_BATCH_PLANNER_H_
#define GATE_BATCH_PLANNER_H_

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <limits>
#include <vector>

#include "gate_batch.h"
#include "qubit_layout.h"

namespace qsim {
namespace gate_batch {

// Fixed SIMD lanes occupy tile positions even when no gate targets them.
struct TileConstraints {
  TileConstraints(const QubitZones& zones, const QubitLayout& layout)
      : tile_qubits(zones.tile_qubits),
        lane_mask(QubitsBelow(
            layout, std::min(zones.lane_qubits, tile_qubits))) {}

  const unsigned tile_qubits;
  const QubitMask lane_mask;

  bool Fits(QubitMask targets) const {
    return PopCount(targets | lane_mask) <= tile_qubits;
  }
};

// Accumulate the target dependencies of pending gates in circuit order.
class ConeHistory {
 public:
  template <typename FP>
  QubitMask Advance(const PendingGate<FP>& gate) {
    // Gather dependencies from every wire touched by the gate.
    QubitMask cone = gate.target_mask;
    ForEachQubit(gate.all_mask, [&](unsigned q) {
      cone |= wires_[q].RequiredTargets(gate.is_diagonal);
    });
    // Each wire inherits the complete cone, including dependencies
    // gathered from the other wires.
    ForEachQubit(gate.all_mask, [&](unsigned q) {
      wires_[q].Record(cone, gate.is_diagonal);
    });
    return cone;
  }

 private:
  // On one wire, a diagonal gate can pass the diagonal gates since the
  // last non-diagonal gate. A non-diagonal gate must wait for both histories.
  struct QubitHistory {
    QubitMask non_diagonal_targets = 0;
    QubitMask diagonal_targets = 0;

    QubitMask RequiredTargets(bool is_diagonal) const {
      if (is_diagonal) return non_diagonal_targets;
      return non_diagonal_targets | diagonal_targets;
    }

    void Record(QubitMask cone, bool is_diagonal) {
      if (is_diagonal) {
        diagonal_targets |= cone;
      } else {
        // The new cone already includes all earlier diagonal requirements.
        non_diagonal_targets = cone;
        diagonal_targets = 0;
      }
    }
  };

  static constexpr unsigned kMaxBitmaskQubits =
      std::numeric_limits<QubitMask>::digits;

  std::array<QubitHistory, kMaxBitmaskQubits> wires_{};
};

// Try merging other cones into each maximal cone. Select the gates whose
// full dependencies fit in the chosen batch, preserving circuit order.
template <typename FP>
class Planner {
 public:
  using PendingGateList = gate_batch::PendingGateList<FP>;

  Planner(const QubitZones& zones, const QubitLayout& layout,
          Stats* stats = nullptr)
      : constraints_(zones, layout), stats_(stats) {}

  template <typename RemapCost>
  Plan PlanNext(const PendingGateList& pending_gates,
                const RemapCost& remap_cost_estimator) const {
    const ScopedTimer timer(stats_ ? &stats_->plan_seconds : nullptr);

    GateCones cones(constraints_);
    for (std::size_t i = 0; i < pending_gates.Size(); ++i) {
      cones.ProcessGate(i, pending_gates[i]);
    }

    const auto maximal_cones = cones.MaximalCones();
    if (maximal_cones.empty()) return {};

    const auto score = [&](QubitMask qubits) {
      return cones.Work(qubits) - remap_cost_estimator(qubits);
    };
    const auto batch_qubits = ChooseBatchQubits(maximal_cones, score);
    return cones.BuildPlan(pending_gates, batch_qubits);
  }

 private:
  struct ScoredQubits {
    double score;
    QubitMask mask;

    bool operator>(const ScoredQubits& other) const {
      return score > other.score;
    }
  };

  // Keep feasible cones in pending order so scoring and plan construction
  // use the same dependency check. Equal cones contribute once per gate.
  class GateCones {
   public:
    explicit GateCones(const TileConstraints& constraints)
        : constraints_(constraints) {}

    void ProcessGate(std::size_t index, const PendingGate<FP>& gate) {
      // Even an infeasible gate constrains the gates that follow it.
      const auto targets = history_.Advance(gate);
      if (!constraints_.Fits(targets)) return;

      cones_.push_back(
          {targets | constraints_.lane_mask, index, gate.IsMultiTarget()});
    }

    std::vector<QubitMask> MaximalCones() const {
      std::vector<QubitMask> masks;
      masks.reserve(cones_.size());
      for (const auto& cone : cones_) masks.push_back(cone.mask);

      // Visit supersets first so we only need to check previously kept masks.
      const auto larger_first = [](QubitMask a, QubitMask b) {
        const unsigned pa = PopCount(a);
        const unsigned pb = PopCount(b);
        return pa != pb ? pa > pb : a < b;
      };
      std::sort(masks.begin(), masks.end(), larger_first);
      masks.erase(std::unique(masks.begin(), masks.end()), masks.end());

      // Starting from maximal cones limits the search. A smaller cone
      // can still score higher if it avoids a remapping pass.
      std::vector<QubitMask> maximal;
      maximal.reserve(masks.size());
      for (QubitMask cone : masks) {
        const bool is_subset = std::any_of(
            maximal.begin(), maximal.end(),
            [cone](QubitMask larger) { return (cone & larger) == cone; });
        if (!is_subset) maximal.push_back(cone);
      }
      return maximal;
    }

    double Work(QubitMask qubits) const {
      constexpr double kGateWeight = 0.25;
      constexpr double kMultiTargetBonus = 4.0;

      std::size_t num_gates = 0;
      std::size_t num_multi = 0;
      for (const auto& cone : cones_) {
        if (!cone.Fits(qubits)) continue;
        ++num_gates;
        num_multi += cone.multi_target;
      }
      return num_gates * kGateWeight + num_multi * kMultiTargetBonus;
    }

    Plan BuildPlan(const PendingGateList& pending_gates,
                   QubitMask batch_qubits) const {
      Plan plan;
      for (const auto& cone : cones_) {
        if (cone.Fits(batch_qubits)) {
          plan.AddGate(cone.index, pending_gates[cone.index].target_mask);
        }
      }
      return plan;
    }

   private:
    struct GateCone {
      QubitMask mask;
      std::size_t index;
      bool multi_target;

      // The mask includes every pending prerequisite, so a subset test
      // also checks dependencies carried through controls.
      bool Fits(QubitMask qubits) const { return (mask & ~qubits) == 0; }
    };

    const TileConstraints constraints_;
    ConeHistory history_;
    std::vector<GateCone> cones_;
  };

  template <typename Score>
  static std::vector<ScoredQubits> RankCones(
      const std::vector<QubitMask>& maximal_cones, const Score& score) {
    std::vector<ScoredQubits> ranked_cones;
    ranked_cones.reserve(maximal_cones.size());
    for (QubitMask cone : maximal_cones) {
      ranked_cones.push_back({score(cone), cone});
    }

    std::sort(ranked_cones.begin(), ranked_cones.end(), std::greater<>());
    return ranked_cones;
  }

  QubitMask MergeCones(QubitMask initial_cone,
                       const std::vector<ScoredQubits>& ranked_cones) const {
    QubitMask batch_qubits = initial_cone;
    for (const auto& cone : ranked_cones) {
      const QubitMask merged = batch_qubits | cone.mask;
      if (constraints_.Fits(merged)) batch_qubits = merged;
    }
    return batch_qubits;
  }

  template <typename Score>
  QubitMask ChooseBatchQubits(
      const std::vector<QubitMask>& maximal_cones, const Score& score) const {
    const auto ranked_cones = RankCones(maximal_cones, score);

    // Merging cones can cost more in swaps than it gains in useful work.
    ScoredQubits best = ranked_cones.front();
    for (const auto& cone : ranked_cones) {
      const QubitMask merged = MergeCones(cone.mask, ranked_cones);

      // The highest-ranked cone already beats or ties every unchanged cone.
      if (merged == cone.mask) continue;

      const ScoredQubits candidate{score(merged), merged};
      if (candidate > best) best = candidate;
    }
    return best.mask;
  }

  const TileConstraints constraints_;
  Stats* stats_;
};

}  // namespace gate_batch
}  // namespace qsim

#endif  // GATE_BATCH_PLANNER_H_
