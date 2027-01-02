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

#include <complex>
#include <cstddef>
#include <limits>
#include <random>
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "../lib/circuit.h"
#include "../lib/fuser_mqubit.h"
#include "../lib/gate.h"
#include "../lib/gate_appl.h"
#include "../lib/gate_batch.h"
#include "../lib/gate_batch_backend_cpu.h"
#include "../lib/gate_batch_builder.h"
#include "../lib/gate_batch_planner.h"
#include "../lib/gate_batch_runner.h"
#include "../lib/gates_qsim.h"
#include "../lib/io.h"
#include "../lib/qubit_layout.h"
#include "../lib/qubit_swap.h"
#include "../lib/seqfor.h"
#include "../lib/simulator_basic.h"

namespace qsim {
namespace gate_batch {
namespace {

TEST(TileForTest, WorkersCoverEachIterationExactlyOnce) {
  for (unsigned size : {0, 2, 17}) {
    for (unsigned workers : {1, 3, 4}) {
      std::vector<unsigned> visits(size);
      for (unsigned id = 0; id < workers; ++id) {
        const TileFor worker(workers, id);
        worker.Run(size, [&](unsigned count, unsigned index, uint64_t i) {
          EXPECT_EQ(count, workers);
          EXPECT_EQ(index, id);
          ASSERT_LT(i, size);
          ++visits[i];
        });
      }
      EXPECT_EQ(visits, std::vector<unsigned>(size, 1));
    }
  }
}

template <typename FP>
void CheckQubitSwaps() {
  constexpr unsigned num_qubits = 16;
  constexpr unsigned simd_bits = 3;
  constexpr unsigned element_size = 2 << simd_bits;
  const std::vector<PositionSwap> swaps{
      {12, 3}, {4, 13}, {5, 14}, {6, 15}, {7, 8}, {10, 11}};

  // Include low bits that would be lost by narrowing double to float.
  std::vector<FP> state(2 << num_qubits);
  for (unsigned i = 0; i < state.size(); ++i) {
    state[i] = FP(i) + FP(0x1p-30);
  }
  const auto original = state;
  ApplyBitPairSwaps(state.data(), num_qubits, simd_bits, swaps, 2);

  // Permute each SIMD group directly, independent of the matrix layout.
  for (unsigned i = 0; i < state.size(); i += element_size) {
    unsigned partner = i / 2;
    for (auto [a, b] : swaps) {
      if (((partner >> a) & 1) != ((partner >> b) & 1)) {
        partner ^= (1u << a) | (1u << b);
      }
    }
    for (unsigned j = 0; j < element_size; ++j) {
      ASSERT_EQ(state[i + j], original[2 * partner + j]) << i + j;
    }
  }
}

TEST(QubitSwapTest, PreservesSinglePrecision) { CheckQubitSwaps<float>(); }
TEST(QubitSwapTest, PreservesDoublePrecision) { CheckQubitSwaps<double>(); }

using Gates = PendingGateList<float>;
using TestCircuit =
    Circuit<std::variant<Gate<float>, ControlledGate<float>, Measurement>>;

Plan FirstPlan(const TestCircuit& circuit, unsigned tile_qubits) {
  const auto gates = std::get<Gates>(Gates::FromCircuit(circuit, 6, 4));
  const QubitZones zones{1, tile_qubits, circuit.num_qubits};
  const QubitLayout layout(circuit.num_qubits);
  const auto remap_cost_estimator =
      MakeCpuRemapCost(QubitsBelow(layout, tile_qubits));
  const Planner<float> planner(zones, layout);
  return planner.PlanNext(gates, remap_cost_estimator);
}

TEST(GateBatchPlannerTest, RemapCostChangesWhichGatesArePacked) {
  const TestCircuit circuit{
      5, {GateX<float>::Create(0, 3), GateX<float>::Create(0, 4)}};
  const auto gates = std::get<Gates>(Gates::FromCircuit(circuit, 6, 4));
  const QubitZones zones{1, 3, 5};
  const QubitLayout layout(5);
  const Planner<float> planner(zones, layout);

  // Both swaps share one CPU pass. A backend with expensive q3 skips it.
  const auto cpu = MakeCpuRemapCost(QubitsBelow(layout, zones.tile_qubits));
  const auto costly_q3 = [](QubitMask tile) {
    return Contains(tile, 3) ? 1.0 : 0.0;
  };
  EXPECT_EQ(planner.PlanNext(gates, cpu).target_mask, MakeQubitMask({3, 4}));
  EXPECT_EQ(planner.PlanNext(gates, costly_q3).target_mask, MakeQubitMask({4}));
}

TEST(GateBatchPlannerTest, PacksIndependentConesAroundFixedLane) {
  const TestCircuit circuit{
      6, {GateCZ<float>::Create(0, 1, 2), GateCZ<float>::Create(0, 3, 4),
          GateX<float>::Create(0, 5)}};
  // The two CZs fill all four remap slots. The lane is not a gate target.
  const auto plan = FirstPlan(circuit, 5);
  EXPECT_EQ(plan.gate_indices, (std::vector<std::size_t>{0, 1}));
  EXPECT_EQ(plan.target_mask, MakeQubitMask({1, 2, 3, 4}));
}

TEST(GateBatchPlannerTest, PreservesIndicesAcrossInfeasibleCones) {
  const TestCircuit circuit{
      4, {GateCNot<float>::Create(0, 1, 2), GateCNot<float>::Create(1, 2, 3),
          GateX<float>::Create(2, 1).ControlledBy({3}),
          GateGPh<float>::Create(3, 0.5f), GateX<float>::Create(4, 0)}};
  // The second CNOT needs three remap slots. Its dependency reaches the
  // controlled X through q3, but the global phase and X on q0 can run.
  const auto plan = FirstPlan(circuit, 3);
  EXPECT_EQ(plan.gate_indices, (std::vector<std::size_t>{0, 3, 4}));
  EXPECT_EQ(plan.target_mask, MakeQubitMask({0, 1, 2}));
}

TEST(GateBatchPlannerTest, OnlyDiagonalGatesCanPassDeferredCZ) {
  const TestCircuit circuit{
      5, {GateCZ<float>::Create(0, 1, 4), GateCZ<float>::Create(1, 1, 2),
          GateHd<float>::Create(2, 1)}};
  // The resident CZ can pass the first CZ. The Hadamard must wait for both.
  const auto plan = FirstPlan(circuit, 3);
  EXPECT_EQ(plan.gate_indices, (std::vector<std::size_t>{1}));
}

TEST(GateBatchPlannerTest, DeferredControlDependencyBlocksLaterTargets) {
  const TestCircuit circuit{
      5, {GateCZ<float>::Create(0, 1, 2), GateHd<float>::Create(1, 4),
          GateX<float>::Create(2, 1).ControlledBy({4}),
          GateHd<float>::Create(3, 1)}};
  // Deferring H(4) blocks the controlled X, which in turn blocks H(1).
  const auto plan = FirstPlan(circuit, 3);
  EXPECT_EQ(plan.gate_indices, (std::vector<std::size_t>{0}));
}

using Simulator = SimulatorBasic<SequentialFor>;
using Runner = GateBatchRunner<
    IO, MultiQubitGateFuser<IO>, CpuGateBatchBackend<IO, Simulator>>;

void CheckBatchSimulation(const TestCircuit& circuit) {
  Simulator simulator(1);
  Runner::StateSpace space(1);
  auto expected = space.Create(circuit.num_qubits);
  space.SetStateUniform(expected);
  for (const auto& op : circuit.ops) ApplyGate(simulator, op, expected);

  Runner::Parameter param;
  param.num_threads = 2;
  for (unsigned width : {3u, circuit.num_qubits}) {
    SCOPED_TRACE(width);
    param.tile_qubits = width;
    auto actual = space.Create(circuit.num_qubits);
    space.SetStateUniform(actual);
    ASSERT_TRUE(Runner::Run(param, circuit, actual));
    for (unsigned i = 0; i < (1u << circuit.num_qubits); ++i) {
      const auto diff = space.GetAmpl(actual, i) - space.GetAmpl(expected, i);
      EXPECT_LT(std::abs(diff), 1e-6) << i;
    }
  }
}

TEST(GateBatchRunnerTest, MatchesDirectApplication) {
  // With three tile bits, q1 is local and q4 selects the tile.
  CheckBatchSimulation(
      {5, {GateZ<float>::Create(0, 0).ControlledBy({1, 4}, {0, 1})}});

  TestCircuit circuit{
      5,
      {GateCZ<float>::Create(0, 0, 4), GateCZ<float>::Create(1, 0, 1),
       GateHd<float>::Create(2, 0)}};
  std::mt19937 rng(42);
  for (unsigned t = 3; t < 15; t += 2) {
    const unsigned q = rng() % 5;
    circuit.ops.push_back(GateT<float>::Create(t, q));
    circuit.ops.push_back(GateCNot<float>::Create(t + 1, q, (q + 1) % 5));
  }
  CheckBatchSimulation(circuit);
}

TEST(GateBatchRunnerTest, MeasuresAndResumesMappedState) {
  Runner::Parameter param;
  param.tile_qubits = 3;
  Runner::StateSpace space(1);
  Runner::QubitMappedState state(space.Create(5));
  space.SetStateZero(state.state);
  const TestCircuit first{
      5, {GateX<float>::Create(0, 4), CreateMeasurement(1, {0, 4})}};
  std::vector<Runner::MeasurementResult> results;
  ASSERT_TRUE(Runner::Run(param, first, state, results));
  ASSERT_EQ(results.size(), 1);
  EXPECT_EQ(results[0].mask, 0b10001);
  EXPECT_EQ(results[0].bits, 0b10000);
  EXPECT_EQ(results[0].bitstring, (Qubits{0, 1}));
  EXPECT_FALSE(state.layout.IsIdentityAt(4));
  EXPECT_EQ(state.GetAmpl(space, 16), std::complex<float>(1, 0));

  const TestCircuit second{5, {GateCNot<float>::Create(0, 4, 0)}};
  ASSERT_TRUE(Runner::Run(param, second, state));
  EXPECT_EQ(state.GetAmpl(space, 17), std::complex<float>(1, 0));
}

TEST(GateBatchRunnerTest, FinalObserverIncludesOutOfOrderDisjointGates) {
  constexpr unsigned last = std::numeric_limits<unsigned>::max();
  const TestCircuit circuit{
      5, {GateX<float>::Create(last, 4), GateX<float>::Create(2, 0)}};
  unsigned calls = 0;
  auto observe = [&](unsigned k, const auto& space, const auto& state) {
    ++calls;
    EXPECT_EQ(k, 0u);
    EXPECT_EQ(space.GetAmpl(state, 17), std::complex<float>(1, 0));
  };
  ASSERT_TRUE(Runner::Run({}, circuit, observe));
  EXPECT_EQ(calls, 1u);
  ASSERT_TRUE(Runner::Run({}, TestCircuit{5, {}}, observe));
  EXPECT_EQ(calls, 1u);
}

TEST(GateBatchRunnerTest, ObserverSeesLogicalOrder) {
  Runner::Parameter param;
  param.tile_qubits = 3;
  const TestCircuit circuit{
      5, {GateX<float>::Create(0, 4), GateX<float>::Create(1, 0)}};
  std::vector<unsigned> observed;
  auto observe = [&](unsigned k, const auto& space, const auto& state) {
    observed.push_back(k);
    EXPECT_EQ(space.GetAmpl(state, 16 + k), std::complex<float>(1, 0));
  };
  ASSERT_TRUE(Runner::Run(param, {0, 1}, circuit, observe));
  EXPECT_EQ(observed, (std::vector<unsigned>{0, 1}));
}

TEST(GateBatchBuilderTest, LocalControlsDoNotAffectTileSelection) {
  const auto x = GateX<float>::Create(0, 1);
  const QubitZones zones{0, 5, 8};
  const QubitLayout layout(8);
  using Fuser = MultiQubitGateFuser<IO>;
  Fuser::Parameter param;

  const auto check = [&](const auto& op, const Qubits& local_qubits,
                         const std::vector<unsigned>& expected_tiles) {
    const TestCircuit circuit{8, {op}};
    auto result = Gates::FromCircuit(circuit, 6, 4);
    ASSERT_TRUE(std::holds_alternative<Gates>(result));
    const auto& pending = std::get<Gates>(result);
    Builder<float, Fuser> builder(param, zones);
    const auto batch =
        builder.Build(pending, {{0}, pending[0].target_mask}, layout);
    ASSERT_TRUE(batch.has_value());
    ASSERT_EQ(batch->size(), 1);

    const auto& gate = batch->front();
    EXPECT_EQ(gate.local_controls.qubits, local_qubits);
    EXPECT_EQ(gate.local_controls.values, local_qubits.empty() ? 0u : 2u);
    std::vector<unsigned> tiles;
    for (unsigned tile = 0; tile < 8; ++tile) {
      if (gate.external_controls.SatisfiedBy(tile)) tiles.push_back(tile);
    }
    EXPECT_EQ(tiles, expected_tiles);
  };

  const std::vector<unsigned> all_tiles{0, 1, 2, 3, 4, 5, 6, 7};
  check(x, {}, all_tiles);
  check(x.ControlledBy({2, 4}, {0, 1}), {2, 4}, all_tiles);
  check(x.ControlledBy({5, 7}, {0, 1}), {}, {4, 6});
  check(x.ControlledBy({2, 4, 5, 7}, {0, 1, 0, 1}), {2, 4}, {4, 6});
}

TEST(GateBatchBuilderTest, RemapsTargetsAndSplitsControlsInPhysicalOrder) {
  const TestCircuit circuit{
      6, {GateCNot<float>::Create(0, 0, 1).ControlledBy(
             {2, 3, 4, 5}, {1, 1, 0, 0})}};
  auto result = Gates::FromCircuit(circuit, 6, 4);
  ASSERT_TRUE(std::holds_alternative<Gates>(result));
  const auto& pending = std::get<Gates>(result);

  QubitLayout layout(6);
  layout.SwapPhysicalPositions(0, 1);
  layout.SwapPhysicalPositions(2, 5);
  const QubitZones zones{0, 4, 6};
  using Fuser = MultiQubitGateFuser<IO>;
  Fuser::Parameter param;
  Builder<float, Fuser> builder(param, zones);
  const auto batch =
      builder.Build(pending, {{0}, pending[0].target_mask}, layout);
  ASSERT_TRUE(batch.has_value());
  ASSERT_EQ(batch->size(), 1);

  const auto& gate = batch->front();
  EXPECT_EQ(gate.qubits, (Qubits{0, 1}));
  EXPECT_EQ(gate.matrix, GateCNot<float>::Create(0, 1, 0).matrix);
  EXPECT_EQ(gate.local_controls.qubits, (Qubits{2, 3}));
  EXPECT_EQ(gate.local_controls.values, 2u);
  for (unsigned tile = 0; tile < 4; ++tile) {
    EXPECT_EQ(gate.external_controls.SatisfiedBy(tile), tile == 2);
  }
}

TEST(PendingGateListTest, RejectsUnsortedObservationTimes) {
  const TestCircuit circuit{1, {GateHd<float>::Create(0, 0)}};
  auto result = Gates::FromCircuit(circuit, 6, 4, {2, 1});
  ASSERT_TRUE(std::holds_alternative<CircuitError>(result));
  EXPECT_EQ(std::get<CircuitError>(result),
            CircuitError::kUnsortedObservationTimes);
}

TEST(PendingGateListTest, MeasuresBeforeObservingAtTheSameTime) {
  const TestCircuit circuit{
      2, {GateHd<float>::Create(1, 0), CreateMeasurement(2, {0}),
          GateHd<float>::Create(2, 1), GateHd<float>::Create(3, 0)}};
  auto result = Gates::FromCircuit(circuit, 6, 4, {1, 2});
  ASSERT_TRUE(std::holds_alternative<Gates>(result));
  auto& gates = std::get<Gates>(result);

  EXPECT_EQ(gates.OpenNextWindow(1), nullptr);
  ASSERT_EQ(gates.Size(), 1);
  EXPECT_EQ(gates[0].gate->time, 1);
  gates.MarkWindowCompleted();

  const auto* measurement = gates.OpenNextWindow(2);
  ASSERT_NE(measurement, nullptr);
  EXPECT_EQ(measurement->time, 2);
  ASSERT_EQ(gates.Size(), 1);
  EXPECT_EQ(gates[0].gate->time, 2);
  gates.MarkWindowCompleted();
  gates.MarkMeasurementCompleted();

  EXPECT_EQ(gates.OpenNextWindow(2), nullptr);
  EXPECT_TRUE(gates.empty());
  EXPECT_EQ(gates.OpenNextWindow(), nullptr);
  ASSERT_EQ(gates.Size(), 1);
  EXPECT_EQ(gates[0].gate->time, 3);
}

TEST(PendingGateListTest, DisjointGatesCannotCrossObservationBoundaries) {
  const TestCircuit circuit{
      2, {GateHd<float>::Create(5, 0), GateHd<float>::Create(3, 1)}};

  // Match the fuser's InvalidTimeOrder case, including the upper endpoint.
  for (unsigned time : {3, 4, 5}) {
    auto result = Gates::FromCircuit(circuit, 6, 4, {time});
    ASSERT_TRUE(std::holds_alternative<CircuitError>(result));
    EXPECT_EQ(
        std::get<CircuitError>(result), CircuitError::kCrossesObservation);
  }

  auto result = Gates::FromCircuit(circuit, 6, 4, {2, 6});
  ASSERT_TRUE(std::holds_alternative<Gates>(result));
  const auto& gates = std::get<Gates>(result);
  EXPECT_EQ(gates[0].gate->time, 3);
  EXPECT_EQ(gates[1].gate->time, 5);
}

TEST(PendingGateListTest, ControlsParticipateInTimeOrdering) {
  const TestCircuit circuit{
      2,
      {GateHd<float>::Create(2, 0),
       GateZ<float>::Create(1, 1).ControlledBy({0})}};
  auto result = Gates::FromCircuit(circuit, 6, 4);
  ASSERT_TRUE(std::holds_alternative<CircuitError>(result));
  EXPECT_EQ(std::get<CircuitError>(result), CircuitError::kQubitTimeOrder);
}

TEST(PendingGateListTest, TimeErrorsTakePrecedenceOverGateWidth) {
  const TestCircuit circuit{
      3, {GateCZ<float>::Create(0, 0, 1), GateHd<float>::Create(1, 3)}};
  auto result = Gates::FromCircuit(circuit, 1, 1);
  ASSERT_TRUE(std::holds_alternative<CircuitError>(result));
  EXPECT_EQ(std::get<CircuitError>(result), CircuitError::kQubitOutOfRange);
}

TEST(PendingGateListTest, CompactionPreservesOrderAndLaterWindows) {
  const TestCircuit circuit{
      3,
      {GateHd<float>::Create(2, 0), GateHd<float>::Create(0, 1),
       GateHd<float>::Create(1, 2), GateHd<float>::Create(3, 1),
       CreateMeasurement(3, {0}), GateHd<float>::Create(4, 0)}};
  auto result = Gates::FromCircuit(circuit, 6, 4);
  ASSERT_TRUE(std::holds_alternative<Gates>(result));
  auto& gates = std::get<Gates>(result);

  const auto times = [&] {
    std::vector<unsigned> pending;
    for (const auto& entry : gates) {
      EXPECT_EQ(&entry, &gates[pending.size()]);
      pending.push_back(entry.gate->time);
    }
    EXPECT_EQ(pending.size(), gates.Size());
    return pending;
  };

  ASSERT_NE(gates.OpenNextWindow(), nullptr);
  EXPECT_EQ(times(), (std::vector<unsigned>{0, 1, 2, 3}));
  gates.MarkCompleted({{3, 1}, gates[3].target_mask | gates[1].target_mask});
  EXPECT_EQ(times(), (std::vector<unsigned>{0, 2}));
  EXPECT_FALSE(gates.AllOperationsCompleted());
  gates.MarkCompleted({{0}, gates[0].target_mask});
  EXPECT_EQ(times(), (std::vector<unsigned>{2}));
  gates.MarkCompleted({{0}, gates[0].target_mask});
  EXPECT_TRUE(gates.empty());
  gates.MarkMeasurementCompleted();
  EXPECT_FALSE(gates.AllOperationsCompleted());

  gates.OpenNextWindow();
  EXPECT_EQ(times(), (std::vector<unsigned>{4}));
  gates.MarkWindowCompleted();
  EXPECT_TRUE(times().empty());
  EXPECT_TRUE(gates.AllOperationsCompleted());
}

TEST(PendingGateListTest, MeasurementsFollowAllGatesAtTheirTime) {
  const TestCircuit circuit{
      3,
      {
          CreateMeasurement(0, {0}),
          CreateMeasurement(1, {2}),
          GateHd<float>::Create(1, 1),
          CreateMeasurement(1, {0}),
          CreateMeasurement(2, {1}),
          GateHd<float>::Create(3, 0),
          CreateMeasurement(4, {2}),
      }};
  auto result = Gates::FromCircuit(circuit, 6, 4);
  ASSERT_TRUE(std::holds_alternative<Gates>(result));
  auto& gates = std::get<Gates>(result);
  const unsigned expected_times[] = {0, 1, 2, 4};
  const std::size_t expected_sizes[] = {0, 1, 0, 1};
  for (std::size_t i = 0; i < 4; ++i) {
    const auto* measurement = gates.OpenNextWindow();
    ASSERT_NE(measurement, nullptr);
    EXPECT_EQ(measurement->time, expected_times[i]);
    if (i == 1) EXPECT_EQ(measurement->qubits, (Qubits{2, 0}));

    EXPECT_EQ(gates.Size(), expected_sizes[i]);
    gates.MarkWindowCompleted();
    EXPECT_TRUE(gates.empty());
    EXPECT_FALSE(gates.AllOperationsCompleted());
    EXPECT_EQ(gates.OpenNextWindow(), measurement);
    gates.MarkMeasurementCompleted();
  }
  EXPECT_EQ(gates.OpenNextWindow(), nullptr);
  EXPECT_TRUE(gates.AllOperationsCompleted());
}

TEST(PendingGateListTest, RepeatedObservationsDoNotReplayGates) {
  const TestCircuit circuit{
      2, {GateHd<float>::Create(1, 0), GateHd<float>::Create(3, 1)}};
  auto result = Gates::FromCircuit(circuit, 6, 4, {0, 1, 1, 2});
  ASSERT_TRUE(std::holds_alternative<Gates>(result));
  auto& gates = std::get<Gates>(result);

  gates.OpenNextWindow(0);
  EXPECT_TRUE(gates.empty());
  EXPECT_FALSE(gates.AllOperationsCompleted());
  gates.OpenNextWindow(1);
  ASSERT_EQ(gates.Size(), 1);
  EXPECT_EQ(gates[0].gate->time, 1);
  gates.MarkWindowCompleted();

  gates.OpenNextWindow(1);
  EXPECT_TRUE(gates.empty());
  gates.OpenNextWindow(2);
  EXPECT_TRUE(gates.empty());
  EXPECT_FALSE(gates.AllOperationsCompleted());
  gates.OpenNextWindow();
  ASSERT_EQ(gates.Size(), 1);
  EXPECT_EQ(gates[0].gate->time, 3);
}

}  // namespace
}  // namespace gate_batch
}  // namespace qsim

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
