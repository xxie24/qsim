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
#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "../lib/circuit.h"
#include "../lib/fuser_mqubit.h"
#include "../lib/gate.h"
#include "../lib/gate_batch.h"
#include "../lib/gate_batch_backend_cpu.h"
#include "../lib/gate_batch_builder.h"
#include "../lib/gates_qsim.h"
#include "../lib/io.h"
#include "../lib/qubit_layout.h"
#include "../lib/qubit_swap.h"
#include "../lib/seqfor.h"
#include "../lib/simulator_basic.h"

namespace qsim {
namespace gate_batch_internal {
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

TEST(GateBatchBuilderTest, KeepsFusedBlocksInOneGate) {
  // CZ followed by H on q4 gives two blocks, H and HZ.
  const TestCircuit circuit{
      6, {GateCZ<float>::Create(0, 2, 4), GateHd<float>::Create(1, 4)}};
  auto result = Gates::FromCircuit(circuit, 6, 4);
  ASSERT_TRUE(std::holds_alternative<Gates>(result));
  const auto& pending = std::get<Gates>(result);
  using Fuser = MultiQubitGateFuser<IO>;
  Fuser::Parameter param;
  param.max_fused_size = 2;
  GateBatchBuilder<float, Fuser> builder(param, {2, 6, 6}, pending);
  auto gates = builder.BuildSingleTile(QubitLayout(6));
  ASSERT_TRUE(gates);
  ASSERT_EQ(gates->size(), 1);
  const auto& gate = gates->front();
  EXPECT_EQ(gate.qubits, (Qubits{2, 4}));
  EXPECT_TRUE(gate.local_controls.qubits.empty());
  ASSERT_EQ(gate.blocks.size(), 2);
  EXPECT_EQ(gate.blocks[0].inputs, (Qubits{0, 2}));
  EXPECT_EQ(gate.blocks[1].inputs, (Qubits{1, 3}));
}

TEST(GateBatchBuilderTest, AppliesPermutationAcrossNonAdjacentQubits) {
  const TestCircuit circuit{14, {GateSwap<float>::Create(0, 1, 4)}};
  auto result = Gates::FromCircuit(circuit, 6, 4);
  ASSERT_TRUE(std::holds_alternative<Gates>(result));
  const auto& pending = std::get<Gates>(result);
  using Fuser = MultiQubitGateFuser<IO>;
  Fuser::Parameter param;
  GateBatchBuilder<float, Fuser> builder(param, {0, 14, 14}, pending);
  auto gates = builder.BuildSingleTile(QubitLayout(14));
  ASSERT_TRUE(gates);
  ASSERT_EQ(gates->size(), 1);
  ASSERT_EQ(gates->front().blocks.size(), 2);

  using Backend = CpuGateBatchBackend<IO, SimulatorBasic<SequentialFor>>;
  struct Options {
    unsigned num_threads = 3;
    unsigned max_fused_size = 2;
    unsigned verbosity = 0;
    unsigned tile_qubits = 14;
  } options;
  auto space = Backend::CreateStateSpace(options);
  auto state = space.Create(14);
  space.SetAllZeros(state);
  space.SetAmpl(state, 2, 0.6f, 0);
  space.SetAmpl(state, 16, 0, 0.8f);
  Backend backend(options, 14, state);
  ASSERT_TRUE(backend.Prepare());
  backend.ExecuteBatch(*gates);
  EXPECT_EQ(space.GetAmpl(state, 2), std::complex<float>(0, 0.8f));
  EXPECT_EQ(space.GetAmpl(state, 16), std::complex<float>(0.6f, 0));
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
    GateBatchBuilder<float, Fuser> builder(param, zones, pending);
    const auto batch = builder.Build({{0}, pending[0].target_mask}, layout);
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
  GateBatchBuilder<float, Fuser> builder(param, zones, pending);
  const auto batch = builder.Build({{0}, pending[0].target_mask}, layout);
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
  EXPECT_FALSE(gates.HasPendingGates());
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
  EXPECT_FALSE(gates.HasPendingGates());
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
    EXPECT_FALSE(gates.HasPendingGates());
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
  EXPECT_FALSE(gates.HasPendingGates());
  EXPECT_FALSE(gates.AllOperationsCompleted());
  gates.OpenNextWindow(1);
  ASSERT_EQ(gates.Size(), 1);
  EXPECT_EQ(gates[0].gate->time, 1);
  gates.MarkWindowCompleted();

  gates.OpenNextWindow(1);
  EXPECT_FALSE(gates.HasPendingGates());
  gates.OpenNextWindow(2);
  EXPECT_FALSE(gates.HasPendingGates());
  EXPECT_FALSE(gates.AllOperationsCompleted());
  gates.OpenNextWindow();
  ASSERT_EQ(gates.Size(), 1);
  EXPECT_EQ(gates[0].gate->time, 3);
}

}  // namespace
}  // namespace gate_batch_internal
}  // namespace qsim

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
