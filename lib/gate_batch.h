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
#include <iterator>
#include <optional>
#include <variant>
#include <vector>

#include "gate.h"
#include "matrix.h"
#include "operation_base.h"
#include "qubit_layout.h"
#include "util.h"

namespace qsim {

namespace gate_batch {

// The planner uses logical qubit indices. The builder maps them to physical
// positions before encoding controls for the backend.
using QubitMask = std::uint64_t;

inline QubitMask MakeQubitMask(const Qubits& qubits) {
  QubitMask mask = 0;
  for (unsigned q : qubits) mask |= QubitMask{1} << q;
  return mask;
}

inline QubitMask QubitsBelow(const QubitLayout& layout, unsigned end) {
  QubitMask mask = 0;
  for (unsigned p = 0; p < end; ++p) {
    mask |= QubitMask{1} << layout.LogicalQubitAt(p);
  }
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

// Counters and timings reported by LogSimulationSummary.
struct Stats {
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

// Accumulate elapsed wall time. A null counter disables timing.
class ScopedTimer {
 public:
  explicit ScopedTimer(double* seconds)
      : seconds_(seconds), start_(seconds ? GetTime() : 0) {}

  ~ScopedTimer() {
    if (seconds_) *seconds_ += GetTime() - start_;
  }

  ScopedTimer(const ScopedTimer&) = delete;
  ScopedTimer& operator=(const ScopedTimer&) = delete;

 private:
  double* const seconds_;
  const double start_;
};

// The layout maps logical qubits to physical bit positions. Only the
// occupants of the remap slots and tile index bits can change.
//
// 0              lane_qubits       tile_qubits       num_qubits
// | SIMD lanes   | remap slots     | tile index bits |
// |--------- offset in tile -------|
//
// Local controls use offsets within a tile. External controls use the
// tile index, where physical position tile_qubits becomes bit zero.
struct QubitZones {
  unsigned lane_qubits = 0;
  unsigned tile_qubits = 0;
  unsigned num_qubits = 0;

  bool IsSingleTile() const { return tile_qubits == num_qubits; }
};

// Result of circuit validation in PendingGateList::FromCircuit.
enum class CircuitError {
  kOk,
  kUnsortedObservationTimes,
  kQubitOutOfRange,
  kQubitTimeOrder,
  kCrossesMeasurement,
  kCrossesObservation,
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
    case CircuitError::kUnsortedObservationTimes:
      return "observation times must be sorted";
    case CircuitError::kQubitOutOfRange:
      return "a gate acts on a qubit outside the circuit";
    case CircuitError::kQubitTimeOrder:
      return "gates on a shared qubit must have strictly increasing times";
    case CircuitError::kCrossesMeasurement:
      return "a gate is scheduled before an earlier measurement";
    case CircuitError::kCrossesObservation:
      return "a gate out of time order crosses an observation boundary";
    case CircuitError::kEmptyMeasurement:
      return "a measurement has no qubits";
    case CircuitError::kMeasurementTimeOrder:
      return "a measurement is scheduled before an earlier gate";
    case CircuitError::kTooManyTargets:
      return "an ordinary gate exceeds the backend limit on target qubits";
    case CircuitError::kTooManyControlledTargets:
      return "a controlled gate exceeds the backend limit on target qubits";
    case CircuitError::kUnsupportedOperation:
      return "only gates, controlled gates, and measurements are supported";
  }
  return "invalid circuit";
}

// Check the original circuit order before sorting or remapping any gates.
class TimeOrder {
 public:
  TimeOrder(unsigned num_qubits,
            const std::vector<unsigned>& observation_times)
      : last_time_(num_qubits), observation_times_(observation_times) {}

  template <typename FP>
  CircuitError Record(
      const BaseOperation& op, const ControlledGate<FP>* controlled,
      const Measurement* measurement) {
    auto error = RecordQubits(op.qubits, op.time);
    if (error != CircuitError::kOk) return error;
    if (controlled) {
      error = RecordQubits(controlled->controlled_by, op.time);
      if (error != CircuitError::kOk) return error;
    }

    // Disjoint operations can step backward within a measurement window.
    if (op.time < last_measurement_) return CircuitError::kCrossesMeasurement;
    if (op.time < max_time_) {
      // The fuser treats both endpoints as observation boundaries.
      const auto it = std::lower_bound(
          observation_times_.begin(), observation_times_.end(), op.time);
      if (it != observation_times_.end() && *it <= max_time_) {
        return CircuitError::kCrossesObservation;
      }
    }
    if (measurement) {
      if (op.qubits.empty()) return CircuitError::kEmptyMeasurement;
      if (op.time < max_time_) return CircuitError::kMeasurementTimeOrder;
      last_measurement_ = op.time;
    }
    max_time_ = std::max(max_time_, op.time);
    return CircuitError::kOk;
  }

 private:
  CircuitError RecordQubits(const Qubits& qubits, unsigned time) {
    for (unsigned q : qubits) {
      if (q >= last_time_.size()) return CircuitError::kQubitOutOfRange;
      if (last_time_[q] && time <= *last_time_[q]) {
        return CircuitError::kQubitTimeOrder;
      }
      last_time_[q] = time;
    }
    return CircuitError::kOk;
  }

  std::vector<std::optional<unsigned>> last_time_;
  const std::vector<unsigned>& observation_times_;
  unsigned max_time_ = 0;
  unsigned last_measurement_ = 0;
};

// A gate to be scheduled. The underlying gate belongs to the caller's circuit.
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

// Indices refer to the current pending window and expire at MarkCompleted().
struct Plan {
  std::vector<std::size_t> gate_indices;
  QubitMask target_mask = 0;  // Union of the gates' logical targets.

  bool empty() const { return gate_indices.empty(); }

  void AddGate(std::size_t index, QubitMask targets) {
    gate_indices.push_back(index);
    target_mask |= targets;
  }
};

// The active window is a contiguous range of unexecuted gates in time order.
// All gate pointers refer to the caller's circuit, which must outlive this list.
template <typename FP>
class PendingGateList {
 public:
  using PendingGate = gate_batch::PendingGate<FP>;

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
      const std::vector<unsigned>& observation_times = {},
      Stats* stats = nullptr) {
    const ScopedTimer timer(stats ? &stats->prepare_seconds : nullptr);
    if (!std::is_sorted(observation_times.begin(), observation_times.end())) {
      return CircuitError::kUnsortedObservationTimes;
    }

    PendingGateList list;
    list.gates_.reserve(circuit.ops.size());
    TimeOrder order(circuit.num_qubits, observation_times);
    auto gate_error = CircuitError::kOk;
    for (const auto& op : circuit.ops) {
      const auto* measurement = OpGetAlternative<Measurement>(op);
      const auto* controlled = OpGetAlternative<ControlledGate<FP>>(op);
      const auto error =
          order.Record(OpBaseOperation(op), controlled, measurement);
      if (error != CircuitError::kOk) return error;

      // Time-order errors take precedence over unsupported gates. Continue
      // validating the remaining operations after the first gate error.
      if (gate_error != CircuitError::kOk) continue;
      if (measurement) {
        list.AddMeasurement(*measurement);
      } else if (controlled) {
        gate_error = list.AddGate(
            *controlled, max_controlled_gate_qubits,
            CircuitError::kTooManyControlledTargets);
      } else if (const auto* gate = OpGetAlternative<Gate<FP>>(op)) {
        gate_error =
            list.AddGate(*gate, max_gate_qubits, CircuitError::kTooManyTargets);
      } else {
        gate_error = CircuitError::kUnsupportedOperation;
      }
    }
    if (gate_error != CircuitError::kOk) return gate_error;

    list.SortGatesByTime();
    list.gate_end_ = list.gates_.size();
    if (stats) stats->num_raw_gates = list.Size();
    return list;
  }

  auto begin() const { return gates_.begin() + first_pending_; }
  auto end() const { return gates_.begin() + gate_end_; }
  std::size_t Size() const { return gate_end_ - first_pending_; }
  bool empty() const { return first_pending_ == gate_end_; }
  const PendingGate& operator[](std::size_t i) const {
    assert(i < Size());
    return begin()[i];
  }

  // Include gates through the next measurement or observation, whichever
  // comes first. Return the measurement if it is due, including on a tie.
  const Measurement* OpenNextWindow(
      std::optional<unsigned> observation_time = std::nullopt) {
    const auto* measurement = NextMeasurement();
    if (measurement &&
        (!observation_time || measurement->time <= *observation_time)) {
      OpenWindowThrough(measurement->time);
      return measurement;
    }

    if (observation_time) {
      OpenWindowThrough(*observation_time);
    } else {
      gate_end_ = gates_.size();
    }
    return nullptr;
  }

  void MarkMeasurementCompleted() {
    assert(NextMeasurement() != nullptr);
    ++next_measurement_;
  }

  // An empty window can still be followed by gates or measurements.
  bool AllOperationsCompleted() const {
    return first_pending_ == gates_.size() && NextMeasurement() == nullptr;
  }

  // Single-tile execution consumes the entire window in order.
  void MarkWindowCompleted() { first_pending_ = gate_end_; }

  void MarkCompleted(const Plan& plan) {
    for (auto i : plan.gate_indices) {
      assert(i < Size());
      auto& pending = gates_[first_pending_ + i];
      assert(pending.gate != nullptr);
      pending.gate = nullptr;
    }

    // Compact toward the end to leave later windows untouched.
    // [A B C D | E F] minus B,D becomes [_ _ A C | E F].
    const auto kept = std::remove_if(
        rbegin(), rend(),
        [](const PendingGate& pending) { return pending.gate == nullptr; });
    first_pending_ = kept.base() - gates_.begin();
  }

 private:
  const Measurement* NextMeasurement() const {
    if (next_measurement_ == measurements_.size()) return nullptr;
    return &measurements_[next_measurement_];
  }

  void OpenWindowThrough(unsigned time_step) {
    gate_end_ = first_pending_;
    while (gate_end_ < gates_.size() &&
           gates_[gate_end_].gate->time <= time_step) {
      ++gate_end_;
    }
  }

  auto rbegin() {
    return std::make_reverse_iterator(gates_.begin() + gate_end_);
  }

  auto rend() {
    return std::make_reverse_iterator(gates_.begin() + first_pending_);
  }

  // Validation guarantees measurements arrive in timestep order. Preserve
  // their qubit order when combining measurements at the same timestep.
  void AddMeasurement(const Measurement& measurement) {
    if (measurements_.empty() ||
        measurements_.back().time != measurement.time) {
      measurements_.push_back(measurement);
    } else {
      auto& qubits = measurements_.back().qubits;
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

  void SortGatesByTime() {
    std::stable_sort(
        gates_.begin(), gates_.end(), [](const auto& a, const auto& b) {
          return a.gate->time < b.gate->time;
        });
  }

  std::vector<Measurement> measurements_;
  std::size_t next_measurement_ = 0;
  std::vector<PendingGate> gates_;
  std::size_t first_pending_ = 0;
  std::size_t gate_end_ = 0;
};

// Bit i of values gives the required value of qubits[i], even when the
// positions in qubits are nonconsecutive.
struct Controls {
  Qubits qubits;
  uint64_t values = 0;

  void Add(unsigned position, bool value) {
    if (value) values |= uint64_t{1} << qubits.size();
    qubits.push_back(position);
  }

  // Sorted controls inside the tile form a prefix. Keep that prefix and
  // return the remaining controls in tile-index coordinates.
  Controls ExtractExternal(unsigned tile_qubits) {
    const auto first =
        std::lower_bound(qubits.begin(), qubits.end(), tile_qubits);
    if (first == qubits.end()) return {};

    Controls external;
    if (first == qubits.begin()) {
      external.qubits.swap(qubits);
    } else {
      external.qubits.assign(first, qubits.end());
      qubits.erase(first, qubits.end());
    }
    for (auto& q : external.qubits) q -= tile_qubits;

    // Split the packed values at the same boundary as the positions.
    external.values = values >> qubits.size();
    values &= (uint64_t{1} << qubits.size()) - 1;
    return external;
  }

  bool SatisfiedBy(uint64_t index) const {
    for (unsigned i = 0; i < qubits.size(); ++i) {
      if (Contains(index, qubits[i]) != Contains(values, i)) return false;
    }
    return true;
  }
};

// Gate in physical qubit order, ready for the backend to apply to a tile.
template <typename FP>
struct ExecutableGate {
  Qubits qubits;
  Matrix<FP> matrix;
  Controls local_controls;     // Bit positions in the offset within a tile.
  Controls external_controls;  // Bit positions in the tile index.
};

}  // namespace gate_batch

}  // namespace qsim

#endif  // GATE_BATCH_H_
