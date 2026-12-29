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

#include <variant>
#include <vector>

#include "gtest/gtest.h"

#include "../lib/circuit.h"
#include "../lib/gate.h"
#include "../lib/gate_batch.h"
#include "../lib/gates_qsim.h"

namespace qsim {
namespace gate_batch_internal {
namespace {

using Gates = PendingGateList<float>;
using TestCircuit =
    Circuit<std::variant<Gate<float>, ControlledGate<float>, Measurement>>;

TEST(PendingGateListTest, DisjointGatesCannotCrossCallbackBoundaries) {
  const TestCircuit circuit{
      2, {GateHd<float>::Create(5, 0), GateHd<float>::Create(3, 1)}};

  // Match the fuser's InvalidTimeOrder case, including the upper endpoint.
  for (unsigned time : {3, 4, 5}) {
    auto result = Gates::FromCircuit(circuit, 6, 4, {time});
    ASSERT_TRUE(std::holds_alternative<CircuitError>(result));
    EXPECT_EQ(
        std::get<CircuitError>(result), CircuitError::kCrossesMeasureTime);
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

  gates.SetGateEnd(0);
  EXPECT_TRUE(times().empty());
  gates.SetGateEnd(gates.MeasurementBoundaries().front().gate_end);
  EXPECT_EQ(times(), (std::vector<unsigned>{0, 1, 2, 3}));
  gates.MarkCompleted({{3, 1}, gates[3].target_mask | gates[1].target_mask});
  EXPECT_EQ(times(), (std::vector<unsigned>{0, 2}));
  EXPECT_EQ(gates.GateEndAtOrBefore(3), 4);
  gates.MarkCompleted({{0}, gates[0].target_mask});
  EXPECT_EQ(times(), (std::vector<unsigned>{2}));
  gates.MarkCompleted({{0}, gates[0].target_mask});
  EXPECT_FALSE(gates.HasPendingGates());

  gates.SetGateEnd(gates.TotalGates());
  EXPECT_EQ(times(), (std::vector<unsigned>{4}));
  gates.MarkWindowCompleted();
  EXPECT_TRUE(times().empty());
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
  const auto& boundaries = gates.MeasurementBoundaries();
  ASSERT_EQ(boundaries.size(), 4);
  EXPECT_EQ(boundaries[0].gate_end, 0);
  EXPECT_EQ(boundaries[1].gate_end, 1);
  EXPECT_EQ(boundaries[1].measurement.qubits, (Qubits{2, 0}));
  EXPECT_EQ(boundaries[2].gate_end, 1);
  EXPECT_EQ(boundaries[3].gate_end, 2);

  for (const auto& boundary : boundaries) {
    gates.SetGateEnd(boundary.gate_end);
    gates.MarkWindowCompleted();
    EXPECT_FALSE(gates.HasPendingGates());
  }
}

}  // namespace
}  // namespace gate_batch_internal
}  // namespace qsim

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
