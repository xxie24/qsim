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
#include <fstream>
#include <optional>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#include "gate_batch.h"
#include "operation_base.h"
#include "qubit_layout.h"
#include "qubit_swap.h"

namespace qsim {

namespace gate_batch_internal {

inline unsigned OnlineProcessors() {
#if defined(_SC_NPROCESSORS_ONLN)
  const long count = sysconf(_SC_NPROCESSORS_ONLN);
  if (count > 0) return static_cast<unsigned>(count);
#endif
  return std::max(1u, std::thread::hardware_concurrency());
}

// Running two SMT threads on the same physical core across independent tiles
// doubles the per-core working set and causes L2 cache thrashing. Clamp the
// active worker count to the physical core count when SMT is enabled.
inline unsigned ActiveThreadCount(unsigned num_threads) {
  if (num_threads <= 1) return num_threads;
#if defined(_OPENMP) && _OPENMP >= 200805
  // State-space loops divide work by the requested worker count.
  num_threads = std::min(num_threads, unsigned(omp_get_thread_limit()));
#endif
  unsigned smt = 0;
  std::ifstream("/sys/devices/system/cpu/smt/active") >> smt;
  const unsigned threads_per_core = smt ? 2 : 1;
  const unsigned cores = std::max(1u, OnlineProcessors() / threads_per_core);
  return std::min(num_threads, cores);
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

}  // namespace gate_batch_internal

template <typename IO, typename Simulator>
class CpuGateBatchBackend {
 public:
  using StateSpace = typename Simulator::StateSpace;
  using State = typename StateSpace::State;
  using fp_type = typename StateSpace::fp_type;
  using TileSimulator = typename gate_batch_internal::ReplaceFor<
      Simulator, gate_batch_internal::TileFor>::type;
  using TileStateSpace = typename TileSimulator::StateSpace;
  using ExecutableGate = gate_batch_internal::ExecutableGate<fp_type>;

  struct Parameter {
    unsigned num_threads = 1;
  };

  static constexpr unsigned kDefaultTileQubits = 18;
  static constexpr unsigned kMaxGateQubits = 6;
  // Common controlled-target limit across CPU simulators.
  static constexpr unsigned kMaxControlledGateQubits = 4;

  template <typename RunnerParameter>
  static StateSpace CreateStateSpace(const RunnerParameter& param) {
    return StateSpace(gate_batch_internal::ActiveThreadCount(param.num_threads));
  }

  template <typename RunnerParameter>
  CpuGateBatchBackend(
      const RunnerParameter& param, unsigned num_qubits, State& state,
      gate_batch_internal::GateBatchStats* stats = nullptr)
      : stats_(stats),
        verbosity_(param.verbosity),
        active_threads_(
            gate_batch_internal::ActiveThreadCount(param.num_threads)),
        min_tile_qubits_(
            std::min(kLaneQubits + param.max_fused_size, num_qubits)),
        partition_(ChoosePartition(num_qubits, param.tile_qubits,
                                   active_threads_)),
        state_data_(state.get()) {
    LogThreadClamp(param.num_threads);
  }

  unsigned TileQubits() const { return partition_.tile_qubits; }

  // SIMD lanes are never remapped to preserve lane-group layout.
  unsigned LaneQubits() const { return kLaneQubits; }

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

  // CPU operations finish before returning to the runner.
  void Synchronize() const {}

 private:
  using TilePartition = gate_batch_internal::TilePartition<StateSpace>;
  using ScopedTimer = gate_batch_internal::ScopedTimer;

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

  void LogThreadClamp(unsigned requested_threads) const {
    if (verbosity_ == 0 || active_threads_ == requested_threads) return;
    IO::messagef(
        "gate-batch runner: using %u of %u requested threads "
        "(physical core and OpenMP limits).\n",
        active_threads_, requested_threads);
  }

  void LogTileSize() const {
    if (verbosity_ <= 1) return;
    IO::messagef(
        "tile size: L=%u, %lld tiles for %u threads.\n", partition_.tile_qubits,
        static_cast<long long>(partition_.num_tiles), active_threads_);
  }

  gate_batch_internal::GateBatchStats* stats_;
  const unsigned verbosity_;
  const unsigned active_threads_;
  const unsigned min_tile_qubits_;
  const TilePartition partition_;
  fp_type* const state_data_;
};

}  // namespace qsim

#endif  // GATE_BATCH_BACKEND_CPU_H_
