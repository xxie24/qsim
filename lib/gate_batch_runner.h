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

// Gate-batched cache-local simulation runner.
//
// Each tile holds 2^tile_qubits amplitudes. When the state spans multiple
// tiles, the runner plans a batch, moves its targets into the tile, and
// applies the batch independently to each tile.
//
// Physical positions in the amplitude index:
//
// 0           lane_qubits                         tile_qubits       num_qubits
// | lane zone |            remap zone             | tile index bits |
//
// SIMD lanes stay fixed. Targets at or above tile_qubits swap into remap
// slots occupied by qubits the batch does not target. Explicit controls can
// stay in the tile index because their values are constant across a tile.
//
// The default planner packs compatible backward causal cones into candidate
// tiles. It scores the gates each tile can run, rewarding multi-target gates
// and charging for qubits that must move into the tile.
//
// Reading guide:
//
//   GateBatchRunner::Run
//     SimulateCircuit
//       PrepareSimulation          validate parameters, extract gates/boundaries
//       ExecuteOperations          run through an observation or circuit end
//         ExecuteWindow            plan, place, build and execute active gates
//           SimulateSingleTile     bypass planning when the state fits one tile
//         Measure                  sample and collapse the full state
//       RestoreIdentityQubitOrder  for State and observer overloads
//       FinishSimulation

#ifndef GATE_BATCH_RUNNER_H_
#define GATE_BATCH_RUNNER_H_

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <random>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "gate.h"
#include "gate_batch.h"
#include "gate_batch_builder.h"
#include "gate_batch_planner.h"
#include "operation_base.h"
#include "qubit_layout.h"
#include "util.h"

namespace qsim {

namespace gate_batch_internal {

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

template <typename T, typename = void>
struct HasMaxFusedSize : std::false_type {};

template <typename T>
struct HasMaxFusedSize<
    T, std::void_t<decltype(std::declval<T>().max_fused_size)>>
    : std::true_type {};

// Move targets into the highest available tile positions above the SIMD
// lanes. Update the layout and return the same swaps for the backend.
class GreedyQubitPlacement {
 public:
  explicit GreedyQubitPlacement(const QubitZones& zones) : zones_(zones) {}

  std::vector<PositionSwap> Place(QubitMask targets, QubitLayout& layout) const {
    std::vector<PositionSwap> swaps;
    auto evict_position = zones_.tile_qubits;
    ForEachQubit(targets, [&](unsigned q) {
      const auto position = layout.PhysicalPositionOf(q);
      if (position < zones_.tile_qubits) return;

      do {
        assert(evict_position > zones_.lane_qubits);
        --evict_position;
      } while (Contains(targets, layout.LogicalQubitAt(evict_position)));
      swaps.push_back({evict_position, position});
    });

    for (const auto& swap : swaps) {
      layout.SwapPhysicalPositions(swap.pos_a, swap.pos_b);
    }
    return swaps;
  }

 private:
  QubitZones zones_;
};

}  // namespace gate_batch_internal

// Derive from these defaults to override either algorithm independently, or
// pass a custom planner template directly. A placement strategy takes the
// zones at construction. Place(targets, layout) updates the layout and
// returns the physical swaps to apply to the state.
template <typename FP,
          template <typename...> class Planner =
              gate_batch_internal::GateBatchPlanner>
struct DefaultGateBatchAlgorithms {
  using GateBatchPlanner = Planner<FP>;
  using QubitPlacement = gate_batch_internal::GreedyQubitPlacement;
};

// For multi-tile runs, GateBatchPlanner reads the zones, pending gates,
// current layout, and packing seed limit. PlanNextGateBatch() selects gates
// from the active window in a legal order, with targets that fit the remap slots.
template <typename IO, typename Fuser, typename GateBatchBackend,
          typename RGen = std::mt19937,
          typename GateBatchAlgorithms =
              DefaultGateBatchAlgorithms<typename GateBatchBackend::fp_type>>
class GateBatchRunner {
 public:
  using StateSpace = typename GateBatchBackend::StateSpace;
  using State = typename GateBatchBackend::State;
  using MeasurementResult = typename StateSpace::MeasurementResult;
  using QubitMappedState = qsim::QubitMappedState<State>;
  using fp_type = typename GateBatchBackend::fp_type;
  // GateBatchBuilder relies on the fuser wrapping every ordinary gate in
  // a FusedGate, as MultiQubitGateFuser does. The deprecated BasicGateFuser
  // passes 3+ qubit gates through unfused and has no max_fused_size.
  static_assert(
      gate_batch_internal::HasMaxFusedSize<typename Fuser::Parameter>::value,
      "GateBatchRunner requires a fuser with max_fused_size "
      "(use MultiQubitGateFuser).");

 private:
  using GateBatchPlanner = typename GateBatchAlgorithms::GateBatchPlanner;
  using QubitPlacement = typename GateBatchAlgorithms::QubitPlacement;

  template <typename ObserverFunc>
  using EnableIfObserverFunc = std::enable_if_t<
      std::is_invocable_v<
          ObserverFunc, unsigned, const StateSpace&, const State&>,
      int>;

 public:
  struct Parameter : public Fuser::Parameter, public GateBatchBackend::Parameter {
    Parameter() { this->max_fused_size = 3; }

    // The CPU backend caps a requested width at the circuit size.
    // Leave unset for automatic tile selection.
    std::optional<unsigned> tile_qubits;
    uint64_t seed = 1;
    // Limit the number of ranked cones tried as seeds for one tile.
    // Zero still tries the highest-ranked cone.
    unsigned max_packing_seeds = 64;
  };

  // Run with either state type and discard the measurement record.
  template <typename Circuit, typename OutputState,
            std::enable_if_t<std::is_same_v<OutputState, State> ||
                                 std::is_same_v<OutputState, QubitMappedState>,
                             int> = 0>
  static bool Run(const Parameter& param, const Circuit& circuit,
                  OutputState& state) {
    std::vector<MeasurementResult> ignored;
    return Run(param, circuit, state, ignored);
  }

  // Appends measurements and leaves the state in standard qubit order.
  template <typename Circuit>
  static bool Run(const Parameter& param, const Circuit& circuit, State& state,
                  std::vector<MeasurementResult>& measurement_results) {
    QubitLayout layout(circuit.num_qubits);
    return RunWithLayout(param, circuit, state, layout, measurement_results,
                         QubitOrderOnExit::kRestoreIdentity);
  }

  // Appends measurements and retains the final layout in state.layout.
  template <typename Circuit>
  static bool Run(const Parameter& param, const Circuit& circuit,
                  QubitMappedState& state,
                  std::vector<MeasurementResult>& measurement_results) {
    return RunWithLayout(param, circuit, state.state, state.layout,
                         measurement_results, QubitOrderOnExit::kKeepPermuted);
  }

  // Start in |0...0> and observe the final state of a nonempty circuit.
  template <typename Circuit, typename ObserverFunc,
            EnableIfObserverFunc<ObserverFunc> = 0>
  static bool Run(
      const Parameter& param, const Circuit& circuit,
      ObserverFunc observe) {
    if (circuit.ops.empty()) {
      return Run(param, std::vector<unsigned>{}, circuit, std::move(observe));
    }
    return Run(
        param, {OpTime(circuit.ops.back())}, circuit, std::move(observe));
  }

  // At each requested time, finish all gates and measurements through that
  // time, restore logical qubit order, then call observe(k, state_space, state).
  // Stop requesting observations once the circuit has finished.
  template <typename Circuit, typename ObserverFunc,
            EnableIfObserverFunc<ObserverFunc> = 0>
  static bool Run(
      const Parameter& param, const std::vector<unsigned>& observation_times,
      const Circuit& circuit, ObserverFunc observe) {
    const StateSpace state_space = GateBatchBackend::CreateStateSpace(param);
    State state = state_space.Create(circuit.num_qubits);
    if (state_space.IsNull(state)) {
      IO::errorf("not enough memory: is the number of qubits too large?\n");
      return false;
    }
    state_space.SetStateZero(state);
    QubitLayout layout(circuit.num_qubits);
    GateBatchRunner runner(param, circuit.num_qubits, state, layout);
    const StateObserver observer{
        observation_times, [&](unsigned k) { observe(k, state_space, state); }};
    std::vector<MeasurementResult> ignored;
    return runner.SimulateCircuit(
        circuit, QubitOrderOnExit::kKeepPermuted, ignored, observer);
  }

 private:
  using GateBatchBuilder = gate_batch_internal::GateBatchBuilder<fp_type, Fuser>;
  using PendingGateList = gate_batch_internal::PendingGateList<fp_type>;
  using QubitZones = gate_batch_internal::QubitZones;
  using CircuitError = gate_batch_internal::CircuitError;

  template <typename Callback>
  struct StateObserver {
    const std::vector<unsigned>& times;
    Callback observe;
  };

  template <typename Callback>
  StateObserver(const std::vector<unsigned>&, Callback)
      -> StateObserver<Callback>;

  // Whether Run undoes the qubit permutation the batches leave behind.
  enum class QubitOrderOnExit { kRestoreIdentity, kKeepPermuted };

  template <typename Circuit>
  static bool RunWithLayout(
      const Parameter& param, const Circuit& circuit, State& state,
      QubitLayout& layout, std::vector<MeasurementResult>& measurement_results,
      QubitOrderOnExit order) {
    if (!SizesMatch(circuit.num_qubits, state.num_qubits()) ||
        !SizesMatch(circuit.num_qubits, layout.NumQubits())) {
      return false;
    }
    GateBatchRunner runner(param, circuit.num_qubits, state, layout);
    return runner.SimulateCircuit(circuit, order, measurement_results);
  }

  GateBatchRunner(
      const Parameter& param, unsigned num_qubits, State& state,
      QubitLayout& layout)
      : param_(param),
        backend_(param, num_qubits, state, &stats_),
        zones_{backend_.LaneQubits(), backend_.TileQubits(), num_qubits},
        layout_(layout),
        rgen_(param.seed) {
    assert(layout_.NumQubits() == num_qubits);
  }

  static bool SizesMatch(unsigned circuit_qubits, unsigned state_qubits) {
    if (circuit_qubits == state_qubits) return true;
    IO::errorf(
        "qsim_gate_batch: the circuit has %u qubits but the state "
        "has %u.\n",
        circuit_qubits, state_qubits);
    return false;
  }

  template <typename Circuit, typename Callback = void (*)(unsigned)>
  bool SimulateCircuit(
      const Circuit& circuit, QubitOrderOnExit order,
      std::vector<MeasurementResult>& results,
      const StateObserver<Callback>& observer = {{}, [](unsigned) {}}) {
    auto pending_gates = PrepareSimulation(circuit, observer.times);
    if (!pending_gates) return false;

    const auto simulation_start = StartSimulationClock();
    for (std::size_t k = 0; k < observer.times.size(); ++k) {
      if (pending_gates->AllOperationsCompleted()) break;
      if (!ExecuteOperations(*pending_gates, results, observer.times[k])) {
        return false;
      }
      RestoreIdentityQubitOrder();
      observer.observe(unsigned(k));
    }

    if (!ExecuteOperations(*pending_gates, results)) return false;
    if (order == QubitOrderOnExit::kRestoreIdentity) {
      RestoreIdentityQubitOrder();
    }
    FinishSimulation(simulation_start);
    return true;
  }

  template <typename Circuit>
  std::optional<PendingGateList> PrepareSimulation(
      const Circuit& circuit,
      const std::vector<unsigned>& observation_times) {
    if (!ValidateParameters() || !backend_.Prepare()) return std::nullopt;

    auto result = PendingGateList::FromCircuit(
        circuit, GateBatchBackend::kMaxGateQubits,
        GateBatchBackend::kMaxControlledGateQubits, observation_times, &stats_);
    if (const auto* error = std::get_if<CircuitError>(&result)) {
      IO::errorf("qsim_gate_batch: %s.\n",
                 gate_batch_internal::CircuitErrorMessage(*error));
      return std::nullopt;
    }

    return std::get<PendingGateList>(std::move(result));
  }

  // Execute through the observation time, or finish the circuit if omitted.
  bool ExecuteOperations(
      PendingGateList& pending_gates,
      std::vector<MeasurementResult>& measurement_results,
      std::optional<unsigned> observation_time = std::nullopt) {
    while (true) {
      const auto* measurement = pending_gates.OpenNextWindow(observation_time);
      if (!ExecuteWindow(pending_gates)) return false;
      if (!measurement) return true;
      if (!Measure(*measurement, measurement_results)) return false;
      pending_gates.MarkMeasurementCompleted();
    }
  }

  bool ValidateParameters() const {
    if (param_.max_fused_size < 2) {
      IO::errorf("qsim_gate_batch: max_fused_size must be at least 2.\n");
      return false;
    }
    if (param_.max_fused_size > GateBatchBackend::kMaxGateQubits) {
      IO::errorf(
          "qsim_gate_batch: max_fused_size must be at most %u.\n",
          GateBatchBackend::kMaxGateQubits);
      return false;
    }
    return true;
  }

  bool SimulateSingleTile(const GateBatchBuilder& builder,
                          PendingGateList& pending_gates) {
    const auto gates = builder.BuildSingleTile(layout_);
    if (!gates) return ReportBuildFailure();
    backend_.ExecuteBatch(*gates);
    pending_gates.MarkWindowCompleted();
    return true;
  }

  static bool ReportBuildFailure() {
    IO::errorf("qsim_gate_batch: fuser failed on a gate batch.\n");
    return false;
  }

  bool ExecuteWindow(PendingGateList& pending_gates) {
    if (!pending_gates.HasPendingGates()) return true;

    const GateBatchBuilder builder(param_, zones_, pending_gates, &stats_);
    if (zones_.IsSingleTile()) return SimulateSingleTile(builder, pending_gates);

    const GateBatchPlanner planner(
        zones_, pending_gates, layout_, param_.max_packing_seeds, &stats_);
    const QubitPlacement placement(zones_);

    while (pending_gates.HasPendingGates()) {
      const auto plan = planner.PlanNextGateBatch();
      if (plan.gate_indices.empty()) return ReportPlanningFailure();

      const auto swaps = placement.Place(plan.target_mask, layout_);
      backend_.ApplySwaps(swaps);

      const auto gates = builder.Build(plan, layout_);
      if (!gates) return ReportBuildFailure();

      backend_.ExecuteBatch(*gates);
      pending_gates.MarkCompleted(plan);
    }
    return true;
  }

  bool ReportPlanningFailure() const {
    IO::errorf(
        "qsim_gate_batch: a gate does not fit the remap slots "
        "of %u tile qubits; use a larger tile_qubits.\n",
        zones_.tile_qubits);
    return false;
  }

  bool Measure(const Measurement& measurement,
               std::vector<MeasurementResult>& measurement_results) {
    Qubits physical_qubits;
    for (unsigned q : measurement.qubits) {
      physical_qubits.push_back(layout_.PhysicalPositionOf(q));
    }
    auto result = backend_.Measure(physical_qubits, rgen_);
    if (!result.valid) {
      IO::errorf("qsim_gate_batch: measurement failed.\n");
      return false;
    }
    // bitstring follows the requested qubit order. Rewrite position-indexed
    // fields into logical coordinates before exposing the result.
    result.mask = 0;
    result.bits = 0;
    for (std::size_t i = 0; i < measurement.qubits.size(); ++i) {
      const auto bit = uint64_t{1} << measurement.qubits[i];
      result.mask |= bit;
      if (result.bitstring[i]) result.bits |= bit;
    }
    measurement_results.push_back(std::move(result));
    return true;
  }

  void RestoreIdentityQubitOrder() {
    while (true) {
      const auto swaps = layout_.StepTowardIdentity();
      if (swaps.empty()) break;
      backend_.ApplySwaps(swaps);
      ++stats_.num_restore_passes;
    }
  }

  double StartSimulationClock() {
    backend_.Synchronize();
    return GetTime();
  }

  // Waits for the backend to finish all work, then logs the run's summary.
  void FinishSimulation(double simulation_start) {
    backend_.Synchronize();
    LogSimulationSummary(simulation_start);
  }

  void LogSimulationSummary(double simulation_start) const {
    if (param_.verbosity == 0) return;

    const auto& s = stats_;
    IO::messagef("simu time is %g seconds.\n", GetTime() - simulation_start);
    IO::messagef(
        "gate-batch runner: %u gate batches, %u restore passes, "
        "%u raw gates, %u executable gates, %u qubit swaps, %u measurements.\n",
        s.num_gate_batches, s.num_restore_passes, s.num_raw_gates,
        s.num_executable_gates, s.num_swaps, s.num_measurements);
    if (param_.verbosity > 1) {
      IO::messagef(
          "breakdown: prepare %g s, plan %g s, swap passes %g s, fuse %g s, "
          "gate passes %g s, measure %g s.\n",
          s.prepare_seconds, s.plan_seconds, s.swap_seconds, s.fuse_seconds,
          s.gate_seconds, s.measure_seconds);
    }
  }

  const Parameter& param_;
  gate_batch_internal::GateBatchStats stats_;
  GateBatchBackend backend_;
  const QubitZones zones_;
  QubitLayout& layout_;
  RGen rgen_;
};

}  // namespace qsim

#endif  // GATE_BATCH_RUNNER_H_
