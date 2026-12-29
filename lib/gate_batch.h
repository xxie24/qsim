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

// Shared gate batch types, circuit validation and pending gate traversal.

#ifndef GATE_BATCH_H_
#define GATE_BATCH_H_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <variant>
#include <vector>

#include "gate.h"
#include "matrix.h"
#include "operation_base.h"
#include "util.h"

namespace qsim {

namespace gate_batch_internal {

// Counters and timings reported by LogSimulationSummary.
struct GateBatchStats {
  unsigned num_gate_batches = 0;
  unsigned num_restore_passes = 0;
  unsigned num_raw_gates = 0;
  unsigned num_swaps = 0;
  unsigned num_executable_gates = 0;
  unsigned num_measurements = 0;
  double prepare_seconds = 0.0;
  double plan_seconds = 0.0;
  double swap_seconds = 0.0;
  double fuse_seconds = 0.0;
  double gate_seconds = 0.0;
  double measure_seconds = 0.0;
};

// Pass a null counter to disable timing for standalone components.
// A backend can synchronize before and after work to time actual execution.
template <typename Backend = void>
class ScopedTimer {
 public:
  explicit ScopedTimer(double* seconds, Backend* backend = nullptr)
      : seconds_(seconds), backend_(backend) {
    if (seconds_) start_ = Now();
  }

  ~ScopedTimer() {
    if (seconds_) *seconds_ += Now() - start_;
  }

  ScopedTimer(const ScopedTimer&) = delete;
  ScopedTimer& operator=(const ScopedTimer&) = delete;

 private:
  double Now() const {
    if constexpr (!std::is_void_v<Backend>) {
      if (backend_) backend_->Synchronize();
    }
    return GetTime();
  }

  double* seconds_;
  Backend* backend_;
  double start_ = 0;
};

// Bit q represents logical qubit q, independent of its physical position.
using QubitMask = std::uint64_t;

inline QubitMask MakeQubitMask(const Qubits& qubits) {
  QubitMask mask = 0;
  for (unsigned q : qubits) mask |= QubitMask{1} << q;
  return mask;
}

inline bool Contains(QubitMask mask, unsigned q) {
  return (mask & (QubitMask{1} << q)) != 0;
}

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

// The zone boundaries of the physical bit-position layout, fixed for the whole
// run:
//
// 0           lane_qubits                         tile_qubits       num_qubits
// | lane zone |            remap zone             | tile index bits |
struct QubitZones {
  unsigned lane_qubits = 0;  // end of the lane zone (start of the remap zone)
  unsigned tile_qubits = 0;  // end of the remap zone
  unsigned num_qubits = 0;

  bool IsSingleTile() const { return tile_qubits == num_qubits; }
};

// A batch of gates from the pending list, in execution order.
struct GateBatchPlan {
  std::vector<std::size_t> gate_indices;
  QubitMask target_mask = 0;  // Union of the gates' logical targets.

  void AddGate(std::size_t index, QubitMask targets) {
    gate_indices.push_back(index);
    target_mask |= targets;
  }
};

// Gate in physical qubit order, ready for the backend to apply to a tile.
template <typename FP>
struct ExecutableGate {
  Qubits qubits;
  Matrix<FP> matrix;
  Qubits controls;                 // physical positions inside the tile
  uint64_t control_values = 0;     // bit i belongs to controls[i]
  uint64_t tile_control_mask = 0;  // positions relative to the tile index
  uint64_t tile_control_values = 0;
};

// Result of circuit validation in PendingGateList::FromCircuit.
enum class CircuitError {
  kOk,
  kUnsortedMeasureTimes,
  kQubitOutOfRange,
  kQubitTimeOrder,
  kCrossesMeasurement,
  kCrossesMeasureTime,
  kEmptyMeasurement,
  kMeasurementTimeOrder,
  kTooManyTargets,
  kTooManyControlledTargets,
  kUnsupportedOperation,
};

inline const char* CircuitErrorMessage(CircuitError error) {
  switch (error) {
    case CircuitError::kOk:
      return "ok";
    case CircuitError::kUnsortedMeasureTimes:
      return "times_to_measure_at must be sorted";
    case CircuitError::kQubitOutOfRange:
      return "a gate acts on a qubit outside the circuit";
    case CircuitError::kQubitTimeOrder:
      return "gates on a shared qubit must have strictly increasing times";
    case CircuitError::kCrossesMeasurement:
      return "a gate is scheduled before an earlier measurement";
    case CircuitError::kCrossesMeasureTime:
      return "a gate out of time order crosses a times_to_measure_at boundary";
    case CircuitError::kEmptyMeasurement:
      return "a measurement has no qubits";
    case CircuitError::kMeasurementTimeOrder:
      return "a measurement is scheduled before an earlier gate";
    case CircuitError::kTooManyTargets:
      return "an ordinary gate has more target qubits than the backend "
             "supports";
    case CircuitError::kTooManyControlledTargets:
      return "a controlled gate has more target qubits than the backend "
             "supports";
    case CircuitError::kUnsupportedOperation:
      return "only gates, controlled gates, and measurements are supported";
  }
  return "invalid circuit";
}

// A circuit gate to be scheduled. Points into the caller's circuit; `index` is
// its position in the flat gate list.
template <typename FP>
struct PendingGate {
  explicit PendingGate(const Gate<FP>& raw_gate)
      : gate(&raw_gate),
        target_mask(MakeQubitMask(raw_gate.qubits)),
        all_mask(target_mask),
        is_diagonal(IsDiagonalGate(raw_gate)) {}

  explicit PendingGate(const ControlledGate<FP>& controlled)
      : PendingGate(static_cast<const Gate<FP>&>(controlled)) {
    controlled_gate = &controlled;
    all_mask |= MakeQubitMask(controlled.controlled_by);
  }

  bool IsMultiTarget() const { return PopCount(target_mask) >= 2; }
  bool TargetsFit(QubitMask tile) const { return (target_mask & ~tile) == 0; }

  const Gate<FP>* gate;
  const ControlledGate<FP>* controlled_gate = nullptr;
  std::size_t index = 0;  // Assigned after sorting by timestep.
  QubitMask target_mask;  // Targets must fit in the tile.
  QubitMask all_mask;     // Targets and controls constrain gate ordering.
  bool is_diagonal;

 private:
  // Whether the gate's matrix is diagonal. Two diagonal gates give the same
  // result in either order, so the planner may swap their order.
  static bool IsDiagonalGate(const Gate<FP>& gate) {
    const auto& matrix = gate.matrix;
    const auto dim = std::size_t{1} << gate.qubits.size();
    assert(matrix.size() == 2 * dim * dim);

    for (std::size_t row = 0; row < dim; ++row) {
      for (std::size_t col = 0; col < dim; ++col) {
        if (row == col) continue;
        const auto k = 2 * (row * dim + col);
        const auto re = matrix[k];
        const auto im = matrix[k + 1];
        if (re != 0 || im != 0) return false;
      }
    }
    return true;
  }
};

// Measure after every gate before gate_end has executed. Measurements at the
// same circuit timestep share one boundary and preserve their qubit-list order.
struct MeasurementBoundary {
  std::size_t gate_end;
  Measurement measurement;
};

// The circuit's gates in timestep order, each marked applied once it has run.
// The list never changes after FromCircuit. All gate pointers refer to the
// caller's circuit, which must outlive this list.
template <typename FP>
class PendingGateList {
 public:
  using PendingGate = gate_batch_internal::PendingGate<FP>;

  PendingGateList() = default;
  PendingGateList(PendingGateList&&) = default;
  PendingGateList& operator=(PendingGateList&&) = default;
  PendingGateList(const PendingGateList&) = delete;
  PendingGateList& operator=(const PendingGateList&) = delete;

  // Controls do not enlarge the target matrix or count toward the backend's
  // target-width limit. Measurements are extracted as execution boundaries.
  template <typename Circuit>
  static std::variant<PendingGateList, CircuitError> FromCircuit(
      const Circuit& circuit, unsigned max_gate_qubits,
      unsigned max_controlled_gate_qubits,
      const std::vector<unsigned>& times_to_measure_at = {},
      GateBatchStats* stats = nullptr) {
    const ScopedTimer timer(stats ? &stats->prepare_seconds : nullptr);
    const auto error =
        ValidateCircuitTimeSteps(circuit, times_to_measure_at);
    if (error != CircuitError::kOk) return error;

    PendingGateList list;
    list.gates_.reserve(circuit.ops.size());
    for (const auto& operation : circuit.ops) {
      const auto error =
          list.AddOp(operation, max_gate_qubits, max_controlled_gate_qubits);
      if (error != CircuitError::kOk) return error;
    }
    list.OrderGatesByTimeStep();
    list.gate_end_ = list.gates_.size();
    list.applied_.assign(list.gates_.size(), 0);
    if (stats) stats->num_raw_gates = list.Size();
    return list;
  }

  std::size_t Size() const { return gates_.size(); }
  const PendingGate& operator[](std::size_t i) const { return gates_[i]; }

  const std::vector<MeasurementBoundary>& MeasurementBoundaries() const {
    return measurement_boundaries_;
  }

  // Exclusive end index of gates at or before `time_step`.
  std::size_t GateEndAtOrBefore(unsigned time_step) const {
    std::size_t gate_end = first_pending_;
    while (gate_end < gates_.size() &&
           gates_[gate_end].gate->time <= time_step) {
      ++gate_end;
    }
    return gate_end;
  }

  // Every pending-gate traversal, including planner seeds and lookahead, stops
  // at this exclusive boundary. Advance it only after the current range drains.
  void SetGateEnd(std::size_t gate_end) {
    assert(gate_end >= first_pending_ && gate_end <= gates_.size());
    gate_end_ = gate_end;
  }

  // The first gate after `gate` not yet applied, or the first one at all when
  // `gate` is nullptr. Stops at the active measurement boundary.
  const PendingGate* NextPending(const PendingGate* gate = nullptr) const {
    auto index = first_pending_;
    if (gate) index = std::max(index, gate->index + 1);
    while (index < gate_end_ && applied_[index]) ++index;
    return index < gate_end_ ? &gates_[index] : nullptr;
  }

  bool HasPendingGates() const { return first_pending_ < gate_end_; }

  // Single-tile execution consumes the entire window in order.
  void MarkWindowCompleted() { first_pending_ = gate_end_; }

  void MarkCompleted(const GateBatchPlan& plan) {
    for (std::size_t i : plan.gate_indices) {
      assert(i >= first_pending_ && i < gate_end_ && !applied_[i]);
      applied_[i] = 1;
    }
    while (first_pending_ < gates_.size() && applied_[first_pending_]) {
      ++first_pending_;
    }
  }

 private:
  // True if sorted contains any item in [low, high].
  static bool HasItemInRange(
      const std::vector<unsigned>& sorted, unsigned low, unsigned high) {
    const auto it = std::lower_bound(sorted.begin(), sorted.end(), low);
    return it != sorted.end() && *it <= high;
  }

  static CircuitError RecordQubitTimeSteps(
      const Qubits& qubits, unsigned time_step,
      std::vector<std::optional<unsigned>>& last_time_steps) {
    for (unsigned q : qubits) {
      if (q >= last_time_steps.size()) return CircuitError::kQubitOutOfRange;
      if (last_time_steps[q] && time_step <= *last_time_steps[q]) {
        return CircuitError::kQubitTimeOrder;
      }
      last_time_steps[q] = time_step;
    }
    return CircuitError::kOk;
  }

  template <typename Operation>
  static CircuitError RecordOpQubitTimeSteps(
      const Operation& operation, unsigned time_step,
      std::vector<std::optional<unsigned>>& last_time_steps) {
    const auto error =
        RecordQubitTimeSteps(OpQubits(operation), time_step, last_time_steps);
    if (error != CircuitError::kOk) return error;
    if (const auto* controlled =
            OpGetAlternative<ControlledGate<FP>>(operation)) {
      return RecordQubitTimeSteps(
          controlled->controlled_by, time_step, last_time_steps);
    }
    return CircuitError::kOk;
  }

  template <typename Circuit>
  static CircuitError ValidateCircuitTimeSteps(
      const Circuit& circuit,
      const std::vector<unsigned>& times_to_measure_at) {
    // Caller-supplied callback timesteps must be non-decreasing for binary
    // search and forward execution.
    if (!std::is_sorted(times_to_measure_at.begin(), times_to_measure_at.end())) {
      return CircuitError::kUnsortedMeasureTimes;
    }
    std::vector<std::optional<unsigned>> last_time_steps(circuit.num_qubits);
    unsigned max_time_step = 0;
    unsigned last_measurement_time = 0;

    for (const auto& operation : circuit.ops) {
      const auto time_step = OpTime(operation);
      // Each qubit's operations must be in bounds, distinct within the op, and
      // strictly increasing in time (including control qubits).
      const auto error =
          RecordOpQubitTimeSteps(operation, time_step, last_time_steps);
      if (error != CircuitError::kOk) return error;

      // Disjoint qubits may step backward in time, except across a prior
      // measurement or a times_to_measure_at callback window.
      if (time_step < last_measurement_time) {
        return CircuitError::kCrossesMeasurement;
      }
      if (time_step < max_time_step &&
          HasItemInRange(times_to_measure_at, time_step, max_time_step)) {
        return CircuitError::kCrossesMeasureTime;
      }
      // Measurements must be non-empty and cannot precede any earlier op.
      if (const auto* measurement = OpGetAlternative<Measurement>(operation)) {
        if (measurement->qubits.empty()) return CircuitError::kEmptyMeasurement;
        if (time_step < max_time_step) {
          return CircuitError::kMeasurementTimeOrder;
        }
        last_measurement_time = time_step;
      }
      max_time_step = std::max(max_time_step, time_step);
    }
    return CircuitError::kOk;
  }

  template <typename Operation>
  CircuitError AddOp(
      const Operation& operation, unsigned max_gate_qubits,
      unsigned max_controlled_gate_qubits) {
    if (const auto* measurement = OpGetAlternative<Measurement>(operation)) {
      AddMeasurement(*measurement);
      return CircuitError::kOk;
    }
    if (const auto* controlled =
            OpGetAlternative<ControlledGate<FP>>(operation)) {
      return AddGate(*controlled, max_controlled_gate_qubits,
                     CircuitError::kTooManyControlledTargets);
    }
    if (const auto* gate = OpGetAlternative<Gate<FP>>(operation)) {
      return AddGate(*gate, max_gate_qubits, CircuitError::kTooManyTargets);
    }
    return CircuitError::kUnsupportedOperation;
  }

  // Validation guarantees measurements arrive in timestep order. Preserve
  // their qubit order when combining measurements at the same timestep.
  void AddMeasurement(const Measurement& measurement) {
    if (measurement_boundaries_.empty() ||
        measurement_boundaries_.back().measurement.time != measurement.time) {
      measurement_boundaries_.push_back({0, measurement});
    } else {
      auto& qubits = measurement_boundaries_.back().measurement.qubits;
      qubits.insert(
          qubits.end(), measurement.qubits.begin(), measurement.qubits.end());
    }
  }

  template <typename GateType>
  CircuitError AddGate(
      const GateType& gate, unsigned max_qubits, CircuitError too_many) {
    if (gate.qubits.size() > max_qubits) return too_many;
    gates_.emplace_back(gate);
    return CircuitError::kOk;
  }

  void OrderGatesByTimeStep() {
    std::stable_sort(
        gates_.begin(), gates_.end(), [](const auto& a, const auto& b) {
          return a.gate->time < b.gate->time;
        });
    for (std::size_t i = 0; i < gates_.size(); ++i) gates_[i].index = i;
    // Each boundary follows all gates in its timestep, including disjoint
    // gates originally listed after a measurement.
    for (auto& boundary : measurement_boundaries_) {
      boundary.gate_end = GateEndAtOrBefore(boundary.measurement.time);
    }
  }

  std::vector<MeasurementBoundary> measurement_boundaries_;
  std::size_t gate_end_ = 0;
  std::vector<PendingGate> gates_;
  // Tracks out-of-order completion. Entries before first_pending_ are ignored.
  std::vector<char> applied_;
  // Every gate before this index is complete.
  std::size_t first_pending_ = 0;
};

}  // namespace gate_batch_internal

}  // namespace qsim

#endif  // GATE_BATCH_H_
