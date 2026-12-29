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
#include <cstdint>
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
    return FuseAndConvert(MapBatch(plan, layout));
  }

  // A single tile needs no scheduling. Preserve the original circuit times.
  std::optional<ExecutableBatch> BuildSingleTile(
      const QubitLayout& layout) const {
    const ScopedTimer timer(stats_ ? &stats_->fuse_seconds : nullptr);
    std::vector<MappedGate> mapped;
    mapped.reserve(pending_gates_.Size());
    for (const auto* gate = pending_gates_.NextPending(); gate != nullptr;
         gate = pending_gates_.NextPending(gate)) {
      mapped.push_back(MapGate(*gate, layout, gate->gate->time));
    }
    return FuseAndConvert(mapped);
  }

 private:
  using MappedGate = std::variant<Gate<FP>, ControlledGate<FP>>;

  std::vector<MappedGate> MapBatch(
      const GateBatchPlan& plan, const QubitLayout& layout) const {
    std::vector<MappedGate> mapped;
    mapped.reserve(plan.gate_indices.size());

    // Gates sharing any target or control retain their order. Independent
    // gates share layers so the fuser can combine them.
    std::vector<unsigned> next_time(zones_.num_qubits, 0);
    for (std::size_t idx : plan.gate_indices) {
      const auto& gate = pending_gates_[idx];
      unsigned time = 0;
      ForEachQubit(gate.all_mask, [&](unsigned q) {
        time = std::max(time, next_time[q]);
      });
      ForEachQubit(gate.all_mask, [&](unsigned q) { next_time[q] = time + 1; });
      mapped.push_back(MapGate(gate, layout, time));
    }
    std::stable_sort(
        mapped.begin(), mapped.end(),
        [](const auto& a, const auto& b) { return OpTime(a) < OpTime(b); });
    return mapped;
  }

  // Target matrix order and control-value order are independent. Sorting the
  // mapped controls must move each required value with its control qubit.
  static MappedGate MapGate(
      const PendingGate<FP>& pending, const QubitLayout& layout,
      unsigned time) {
    auto target = MapTargets(*pending.gate, layout, time);
    if (pending.controlled_gate == nullptr) return target;

    struct MappedControl {
      unsigned position;
      unsigned value;
    };
    const auto& raw = *pending.controlled_gate;
    std::vector<MappedControl> controls;
    controls.reserve(raw.controlled_by.size());
    for (unsigned i = 0; i < raw.controlled_by.size(); ++i) {
      controls.push_back(
          {layout.PhysicalPositionOf(raw.controlled_by[i]),
           unsigned((raw.cmask >> i) & 1)});
    }
    std::sort(
        controls.begin(), controls.end(),
        [](const auto& a, const auto& b) { return a.position < b.position; });

    ControlledGate<FP> physical;
    static_cast<Gate<FP>&>(physical) = std::move(target);
    physical.cmask = 0;
    for (const MappedControl& control : controls) {
      physical.cmask |= uint64_t{control.value}
                        << physical.controlled_by.size();
      physical.controlled_by.push_back(control.position);
    }
    return physical;
  }

  // Sorts the qubits in ascending order, as the simulator expects, and permutes
  // the matrix to match.
  static void NormalizeGateQubitOrder(Qubits& qubits, Matrix<FP>& matrix) {
    const auto permutation = NormalToGateOrderPermutation(qubits);
    if (permutation.empty()) return;

    MatrixShuffle(permutation, qubits.size(), matrix);
    std::sort(qubits.begin(), qubits.end());
  }

  // Returns `raw_gate` rewritten to act on the physical positions that `layout`
  // stores its logical qubits at, with the qubits sorted as the simulator
  // expects.
  static Gate<FP> MapTargets(
      const Gate<FP>& raw_gate, const QubitLayout& layout, unsigned time) {
    // kind, params and swapped keep their zero defaults; the fuser ignores
    // them.
    Gate<FP> physical_gate{};
    physical_gate.time = time;
    for (unsigned q : raw_gate.qubits) {
      physical_gate.qubits.push_back(layout.PhysicalPositionOf(q));
    }
    physical_gate.matrix = raw_gate.matrix;
    NormalizeGateQubitOrder(physical_gate.qubits, physical_gate.matrix);
    return physical_gate;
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
      const auto& const_operation = std::as_const(operation);
      if (const auto* controlled =
              OpGetAlternative<ControlledGate<FP>>(const_operation)) {
        executable.push_back(MakeExecutableGate(*controlled));
      } else {
        auto* fused = OpGetAlternative<FusedGate<FP>>(operation);
        assert(fused != nullptr);
        executable.push_back(MakeExecutableGate(*fused));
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
      const auto value = (controlled.cmask >> i) & 1;
      if (position < zones_.tile_qubits) {
        gate.control_values |= value << gate.controls.size();
        gate.controls.push_back(position);
      } else {
        const auto bit = uint64_t{1} << (position - zones_.tile_qubits);
        gate.tile_control_mask |= bit;
        if (value) gate.tile_control_values |= bit;
      }
    }
    return gate;
  }

  const typename Fuser::Parameter& param_;
  const QubitZones& zones_;
  const PendingGateList<FP>& pending_gates_;
  GateBatchStats* stats_;
};

}  // namespace gate_batch_internal
}  // namespace qsim

#endif  // GATE_BATCH_BUILDER_H_
