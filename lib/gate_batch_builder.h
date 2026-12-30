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

#ifndef GATE_BATCH_BUILDER_H_
#define GATE_BATCH_BUILDER_H_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <optional>
#include <utility>
#include <variant>
#include <vector>

#include "gate.h"
#include "gate_batch.h"
#include "matrix.h"
#include "operation_base.h"
#include "qubit_layout.h"

namespace qsim {
namespace gate_batch_internal {

// Map logical gates to the current layout, fuse them, and separate tile
// controls from local controls. The resulting gates own their matrices.
template <typename FP, typename Fuser>
class GateBatchBuilder {
 public:
  using ExecutableBatch = std::vector<ExecutableGate<FP>>;

  GateBatchBuilder(
      const typename Fuser::Parameter& param, const QubitZones& zones,
      const PendingGateList<FP>& pending_gates, GateBatchStats* stats = nullptr)
      : param_(param), zones_(zones), pending_gates_(pending_gates),
        stats_(stats) {}

  std::optional<ExecutableBatch> Build(
      const GateBatchPlan& plan, const QubitLayout& layout) const {
    const ScopedTimer timer(stats_ ? &stats_->fuse_seconds : nullptr);
    std::vector<MappedGate> mapped;
    mapped.reserve(plan.gate_indices.size());
    for (const auto& [index, time] : ScheduleGates(plan)) {
      mapped.push_back(MapGate(pending_gates_[index], layout, time));
    }
    return FuseAndConvert(mapped);
  }

  // A single tile needs no scheduling. Preserve the original circuit times.
  std::optional<ExecutableBatch> BuildSingleTile(
      const QubitLayout& layout) const {
    const ScopedTimer timer(stats_ ? &stats_->fuse_seconds : nullptr);
    std::vector<MappedGate> mapped;
    mapped.reserve(pending_gates_.Size());
    for (const auto& pending : pending_gates_) {
      mapped.push_back(MapGate(pending, layout, pending.gate->time));
    }
    return FuseAndConvert(mapped);
  }

 private:
  using MappedGate = std::variant<Gate<FP>, ControlledGate<FP>>;

  struct ScheduledGate {
    std::size_t index;
    unsigned time;
  };

  // Sort the schedule before constructing mapped gates. Stable sorting
  // preserves the planner's order among gates in the same layer.
  std::vector<ScheduledGate> ScheduleGates(const GateBatchPlan& plan) const {
    std::vector<ScheduledGate> schedule;
    schedule.reserve(plan.gate_indices.size());

    // Gates sharing a target or control retain their order. Independent
    // gates can share a layer.
    std::vector<unsigned> next_time(zones_.num_qubits, 0);
    for (std::size_t index : plan.gate_indices) {
      const auto all_mask = pending_gates_[index].all_mask;
      unsigned time = 0;
      ForEachQubit(all_mask, [&](unsigned q) {
        time = std::max(time, next_time[q]);
      });
      ForEachQubit(all_mask, [&](unsigned q) { next_time[q] = time + 1; });
      schedule.push_back({index, time});
    }
    std::stable_sort(
        schedule.begin(), schedule.end(),
        [](const auto& a, const auto& b) { return a.time < b.time; });
    return schedule;
  }

  static MappedGate MapGate(
      const PendingGate<FP>& pending, const QubitLayout& layout,
      unsigned time) {
    auto target = MapTargets(*pending.gate, layout, time);
    if (!pending.controlled_gate) return target;

    ControlledGate<FP> physical;
    static_cast<Gate<FP>&>(physical) = std::move(target);
    MapControls(*pending.controlled_gate, layout, physical);
    return physical;
  }

  static Gate<FP> MapTargets(
      const Gate<FP>& gate, const QubitLayout& layout, unsigned time) {
    Gate<FP> mapped{};
    mapped.time = time;
    mapped.matrix = gate.matrix;
    mapped.qubits.reserve(gate.qubits.size());
    for (unsigned q : gate.qubits) {
      mapped.qubits.push_back(layout.PhysicalPositionOf(q));
    }

    // Apply the same permutation to the matrix and its target positions.
    const auto order = NormalToGateOrderPermutation(mapped.qubits);
    if (!order.empty()) {
      MatrixShuffle(order, order.size(), mapped.matrix);
      for (unsigned i = 0; i < order.size(); ++i) {
        mapped.qubits[i] = layout.PhysicalPositionOf(gate.qubits[order[i]]);
      }
    }
    return mapped;
  }

  static void MapControls(
      const ControlledGate<FP>& gate, const QubitLayout& layout,
      ControlledGate<FP>& mapped) {
    // Index both masks by physical position so each control keeps its value
    // when we emit the controls in increasing order.
    QubitMask controls = 0;
    QubitMask ones = 0;
    for (unsigned i = 0; i < gate.controlled_by.size(); ++i) {
      const auto position = layout.PhysicalPositionOf(gate.controlled_by[i]);
      const auto bit = QubitMask{1} << position;
      controls |= bit;
      if (Contains(gate.cmask, i)) ones |= bit;
    }

    mapped.cmask = 0;
    mapped.controlled_by.reserve(gate.controlled_by.size());
    ForEachQubit(controls, [&](unsigned position) {
      if (Contains(ones, position)) {
        mapped.cmask |= QubitMask{1} << mapped.controlled_by.size();
      }
      mapped.controlled_by.push_back(position);
    });
  }

  std::optional<ExecutableBatch> FuseAndConvert(
      const std::vector<MappedGate>& mapped) const {
    // The fuser tracks dependencies on targets and controls, including controls
    // above the tile. Only targets of ordinary gates enter fused matrices, so
    // those matrices still act entirely within the tile.
    auto fused_ops = Fuser::FuseGates(param_, zones_.num_qubits, mapped);
    if (fused_ops.empty() && !mapped.empty()) {
      return std::nullopt;
    }

    // Controlled gates pass through the fuser as const pointers into
    // mapped. Copy their data before the mapped gates expire.
    ExecutableBatch executable;
    executable.reserve(fused_ops.size());
    for (auto& operation : fused_ops) {
      if (auto* fused = OpGetAlternative<FusedGate<FP>>(operation)) {
        executable.push_back(MakeExecutableGate(*fused));
      } else {
        const auto* controlled =
            OpGetAlternative<ControlledGate<FP>>(std::as_const(operation));
        assert(controlled != nullptr);
        executable.push_back(MakeExecutableGate(*controlled));
      }
    }
    return executable;
  }

  ExecutableGate<FP> MakeExecutableGate(FusedGate<FP>& fused) const {
    // Fused qubits are sorted, so the last index determines tile containment.
    assert(fused.qubits.empty() || fused.qubits.back() < zones_.tile_qubits);
    ExecutableGate<FP> gate;
    gate.qubits = std::move(fused.qubits);
    gate.matrix = std::move(fused.matrix);
    return gate;
  }

  // Split controls by physical position after remapping. The backend sees
  // local control indices plus a predicate on the tile index.
  ExecutableGate<FP> MakeExecutableGate(
      const ControlledGate<FP>& controlled) const {
    ExecutableGate<FP> gate;
    gate.qubits = controlled.qubits;
    gate.matrix = controlled.matrix;
    for (unsigned i = 0; i < controlled.controlled_by.size(); ++i) {
      const auto position = controlled.controlled_by[i];
      const bool value = Contains(controlled.cmask, i);
      if (position < zones_.tile_qubits) {
        gate.local_controls.Add(position, value);
      } else {
        gate.external_controls.Add(position - zones_.tile_qubits, value);
      }
    }
    return gate;
  }

  const typename Fuser::Parameter& param_;
  const QubitZones zones_;
  const PendingGateList<FP>& pending_gates_;
  GateBatchStats* stats_;
};

}  // namespace gate_batch_internal
}  // namespace qsim

#endif  // GATE_BATCH_BUILDER_H_
