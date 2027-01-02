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

// CPU backend for the gate-batched runner.

#ifndef GATE_BATCH_BACKEND_CPU_H_
#define GATE_BATCH_BACKEND_CPU_H_

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <optional>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "gate_batch.h"
#include "operation_base.h"
#include "qubit_layout.h"
#include "qubit_swap.h"

namespace qsim {

namespace gate_batch {

// Move targets into the highest available tile positions above the SIMD
// lanes. Update the layout and return the same swaps for the backend.
struct GreedyQubitPlacement {
  static std::vector<PositionSwap> Place(
      QubitMask targets, const QubitZones& zones, QubitLayout& layout) {
    std::vector<PositionSwap> swaps;
    auto evict_position = zones.tile_qubits;
    ForEachQubit(targets, [&](unsigned q) {
      const auto position = layout.PhysicalPositionOf(q);
      if (position < zones.tile_qubits) return;

      do {
        assert(evict_position > zones.lane_qubits);
        --evict_position;
      } while (Contains(targets, layout.LogicalQubitAt(evict_position)));
      swaps.push_back({evict_position, position});
    });

    for (const auto& swap : swaps) {
      layout.SwapPhysicalPositions(swap.pos_a, swap.pos_b);
    }
    return swaps;
  }
};

// All swaps in a batch share the cost of one pass over the state.
inline auto MakeCpuRemapCost(QubitMask resident) {
  return [resident](QubitMask targets) {
    constexpr double kRemapCost = 0.5;
    constexpr double kSwapCost = 1.0 / 16;
    const unsigned swaps = PopCount(targets & ~resident);
    return swaps == 0 ? 0.0 : kRemapCost + swaps * kSwapCost;
  };
}

// Leave thread placement to the OpenMP runtime and the caller.
inline unsigned ActiveThreadCount(unsigned num_threads) {
  if (num_threads == 0) return 0;  // Prepare() rejects an invalid request.
#ifndef _OPENMP
  return 1;
#elif _OPENMP >= 200805
  // State-space loops divide work by the requested worker count.
  return std::min(num_threads, unsigned(omp_get_thread_limit()));
#else
  return num_threads;
#endif
}

template <typename StateSpace>
struct TilePartition {
  TilePartition(unsigned state_qubits, unsigned tile_width)
      : num_state_qubits(state_qubits),
        tile_qubits(tile_width),
        scalars_per_tile(StateSpace::MinSize(tile_width)),
        num_tiles(int64_t{1} << (state_qubits - tile_width)) {}

  unsigned num_state_qubits;
  unsigned tile_qubits;
  uint64_t scalars_per_tile;
  int64_t num_tiles;
};

// One worker owns a whole tile unless the team shares a single tile.
// In that case each worker runs its slice of every gate's amplitude loop.
struct TileFor {
  explicit TileFor(unsigned num_threads, unsigned thread_id = 0)
      : num_threads_(num_threads), thread_id_(thread_id) {}

  template <typename Function, typename... Args>
  void Run(uint64_t size, Function&& func, Args&&... args) const {
    uint64_t begin = 0;
    uint64_t end = size;
    if (num_threads_ > 1) {
      begin = size * thread_id_ / num_threads_;
      end = size * (thread_id_ + 1) / num_threads_;
    }
    for (uint64_t i = begin; i < end; ++i) {
      func(num_threads_, thread_id_, i, args...);
    }
  }

 private:
  const unsigned num_threads_;
  const unsigned thread_id_;
};

template <typename Simulator, typename NewFor>
struct ReplaceFor;

template <
    template <typename...> class SimulatorT, typename For, typename NewFor,
    typename... Rest>
struct ReplaceFor<SimulatorT<For, Rest...>, NewFor> {
  using type = SimulatorT<NewFor, Rest...>;
};

}  // namespace gate_batch

template <typename IO, typename Simulator>
class CpuGateBatchBackend {
 public:
  using QubitPlacement = gate_batch::GreedyQubitPlacement;
  using StateSpace = typename Simulator::StateSpace;
  using State = typename StateSpace::State;
  using fp_type = typename StateSpace::fp_type;
  using TileSimulator = typename gate_batch::ReplaceFor<
      Simulator, gate_batch::TileFor>::type;
  using TileStateSpace = typename TileSimulator::StateSpace;
  using ExecutableGate = gate_batch::ExecutableGate<fp_type>;

  struct Parameter {
    unsigned num_threads = 1;
  };

  static constexpr unsigned kDefaultTileQubits = 18;
  static constexpr unsigned kMaxGateQubits = 6;
  // Common controlled-target limit across CPU simulators.
  static constexpr unsigned kMaxControlledGateQubits = 4;

  template <typename RunnerParameter>
  static StateSpace CreateStateSpace(const RunnerParameter& param) {
    return StateSpace(gate_batch::ActiveThreadCount(param.num_threads));
  }

  template <typename RunnerParameter>
  CpuGateBatchBackend(
      const RunnerParameter& param, unsigned num_qubits, State& state,
      gate_batch::Stats* stats = nullptr)
      : stats_(stats),
        verbosity_(param.verbosity),
        active_threads_(gate_batch::ActiveThreadCount(param.num_threads)),
        min_tile_qubits_(
            std::min(kLaneQubits + param.max_fused_size, num_qubits)),
        partition_(ChoosePartition(num_qubits, param.tile_qubits,
                                   active_threads_)),
        state_data_(state.get()) {}

  gate_batch::QubitZones Zones() const {
    return {kLaneQubits, partition_.tile_qubits, partition_.num_state_qubits};
  }

  bool Prepare() {
    if (active_threads_ == 0) {
      IO::errorf("qsim_gate_batch: num_threads must be at least 1.\n");
      return false;
    }
    if (partition_.tile_qubits < min_tile_qubits_) {
      IO::errorf(
          "qsim_gate_batch: tile_qubits must be at least %u (SIMD lane "
          "qubits plus max_fused_size).\n",
          min_tile_qubits_);
      return false;
    }
    LogTileSize();
    return true;
  }

  auto MakeRemapCost(const QubitLayout& layout) const {
    return gate_batch::MakeCpuRemapCost(
        gate_batch::QubitsBelow(layout, partition_.tile_qubits));
  }

  void PlaceQubits(gate_batch::QubitMask targets, QubitLayout& layout) {
    ApplySwaps(QubitPlacement::Place(targets, Zones(), layout));
  }

  void ApplySwaps(const std::vector<PositionSwap>& swaps) {
    if (swaps.empty()) return;
    if (stats_) stats_->num_swaps += swaps.size();
    const ScopedTimer timer(stats_ ? &stats_->swap_seconds : nullptr);
    ApplyBitPairSwaps(
        state_data_, partition_.num_state_qubits, kLaneQubits, swaps,
        active_threads_);
  }

  void ExecuteBatch(const std::vector<ExecutableGate>& gates) const {
    assert(std::all_of(gates.begin(), gates.end(), [](const auto& gate) {
      return gate.qubits.size() <= kMaxGateQubits;
    }));
    if (stats_) {
      ++stats_->num_gate_batches;
      stats_->num_executable_gates += gates.size();
    }
    const ScopedTimer timer(stats_ ? &stats_->gate_seconds : nullptr);
    if (partition_.num_tiles == 1) {
      ExecuteSingleTileBatch(gates);
    } else {
      ExecuteIndependentTiles(gates);
    }
  }

  template <typename RGen>
  typename StateSpace::MeasurementResult Measure(
      const Qubits& physical_qubits, RGen& rgen) const {
    const ScopedTimer timer(stats_ ? &stats_->measure_seconds : nullptr);
    auto full_view =
        StateSpace::Create(state_data_, partition_.num_state_qubits);
    StateSpace state_space(active_threads_);
    auto result = state_space.Measure(physical_qubits, rgen, full_view);
    if (stats_ && result.valid) ++stats_->num_measurements;
    return result;
  }

  // CPU work completes before each backend call returns.
  void Synchronize() const {}

 private:
  using TilePartition = gate_batch::TilePartition<StateSpace>;
  using ScopedTimer = gate_batch::ScopedTimer;

  static TilePartition ChoosePartition(
      unsigned num_qubits, std::optional<unsigned> requested,
      unsigned num_threads) {
    if (requested) return {num_qubits, std::min(*requested, num_qubits)};

    // Share one tile if default-sized tiles would leave workers idle.
    const unsigned width = std::min(num_qubits, kDefaultTileQubits);
    const TilePartition partition(num_qubits, width);
    if (partition.num_tiles < num_threads) return {num_qubits, num_qubits};
    return partition;
  }

  // MinSize(0) is one SIMD group, with two scalars per amplitude.
  static inline const unsigned kLaneQubits =
      std::log2(StateSpace::MinSize(0) / 2);

  static void ExecuteGate(
      const TileSimulator& simulator, const ExecutableGate& gate,
      uint64_t tile_index, typename TileStateSpace::State& view) {
    if (!gate.external_controls.SatisfiedBy(tile_index)) return;

    const auto& local = gate.local_controls;
    if (local.qubits.empty()) {
      simulator.ApplyGate(gate.qubits, gate.matrix.data(), view);
    } else {
      simulator.ApplyControlledGate(
          gate.qubits, local.qubits, local.values, gate.matrix.data(), view);
    }
  }

  void ExecuteGatesOnTile(
      const std::vector<ExecutableGate>& gates, uint64_t tile_index) const {
    const TileSimulator simulator(1);
    auto* data = state_data_ + tile_index * partition_.scalars_per_tile;
    auto view = TileStateSpace::Create(data, partition_.tile_qubits);
    for (const auto& gate : gates) {
      ExecuteGate(simulator, gate, tile_index, view);
    }
  }

  void ExecuteSingleTileBatch(const std::vector<ExecutableGate>& gates) const {
#ifdef _OPENMP
    constexpr unsigned kMinParallelQubits = 14;
    if (active_threads_ > 1 && partition_.tile_qubits >= kMinParallelQubits) {
#pragma omp parallel num_threads(active_threads_)
      {
        const TileSimulator simulator(omp_get_num_threads(),
                                      omp_get_thread_num());
        auto view = TileStateSpace::Create(state_data_, partition_.tile_qubits);
        for (const auto& gate : gates) {
          ExecuteGate(simulator, gate, 0, view);
          // The next gate can read amplitudes written by any worker.
#pragma omp barrier
        }
      }
      return;
    }
#endif
    ExecuteGatesOnTile(gates, 0);
  }

  void ExecuteIndependentTiles(const std::vector<ExecutableGate>& gates) const {
#pragma omp parallel for schedule(dynamic, 1) num_threads(active_threads_)
    for (int64_t tile_index = 0; tile_index < partition_.num_tiles;
         ++tile_index) {
      ExecuteGatesOnTile(gates, tile_index);
    }
  }

  void LogTileSize() const {
    if (verbosity_ <= 1) return;
    IO::messagef(
        "tile size: L=%u, %lld tiles for %u threads.\n", partition_.tile_qubits,
        static_cast<long long>(partition_.num_tiles), active_threads_);
  }

  gate_batch::Stats* stats_;
  const unsigned verbosity_;
  const unsigned active_threads_;
  const unsigned min_tile_qubits_;
  const TilePartition partition_;
  fp_type* const state_data_;
};

}  // namespace qsim

#endif  // GATE_BATCH_BACKEND_CPU_H_
