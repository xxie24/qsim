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

#ifndef GATE_BATCH_TYPES_H_
#define GATE_BATCH_TYPES_H_

#include <cstddef>
#include <cstdint>
#include <vector>

#include "matrix.h"
#include "operation_base.h"

namespace qsim {
namespace gate_batch_internal {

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
  template <typename Backend>
  static QubitZones ForBackend(const Backend& backend, unsigned num_qubits) {
    QubitZones zones;
    zones.num_qubits = num_qubits;
    zones.tile_qubits = backend.TileQubits();
    zones.lane_qubits = backend.LaneQubits();
    return zones;
  }

  bool IsSingleTile() const { return tile_qubits == num_qubits; }
  unsigned NumRemapSlots() const {
    return tile_qubits > lane_qubits ? tile_qubits - lane_qubits : 0u;
  }

  unsigned lane_qubits = 0;  // end of the lane zone (start of the remap zone)
  unsigned tile_qubits = 0;  // end of the remap zone
  unsigned num_qubits = 0;
};

// A batch of gates from the pending list, in execution order.
class GateBatchPlan {
 public:
  void AddGate(std::size_t pending_index, QubitMask targets) {
    pending_gate_indices_.push_back(pending_index);
    target_mask_ |= targets;
  }

  std::size_t NumGates() const { return pending_gate_indices_.size(); }

  const std::vector<std::size_t>& PendingGateIndices() const {
    return pending_gate_indices_;
  }

  // Indexed by logical qubit. Each marked target must fit in the tile.
  QubitMask TargetMask() const { return target_mask_; }

 private:
  std::vector<std::size_t> pending_gate_indices_;
  QubitMask target_mask_ = 0;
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

}  // namespace gate_batch_internal
}  // namespace qsim

#endif  // GATE_BATCH_TYPES_H_
