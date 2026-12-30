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

// Qubit swaps as matrix transposes
//
// 1. Viewing the state vector as an array of small matrices
//
// A linear scan over swapped qubits touches distant memory pages for one
// element at a time. Instead, we view the state vector as an array of small
// matrices (M0, M1, ...) and finish each matrix before moving on, keeping
// touched pages hot in cache.
//
// Partition the amplitude bit positions into four fields:
//
//   [ H_bits ][ Outer_bits ][ L_bits ][          Element_bits          ]
//     row       matrix (O)     col      untouched low bits + SIMD bits
//
//   - Element_bits: SIMD lane bits plus any untouched bits below the lowest
//     swapped position. Each element moves as one contiguous block of scalars.
//   - H_bits / L_bits: Paired swapped bits that select (row, col) inside one
//     2^k x 2^k matrix (k = number of H/L pairs).
//   - Outer_bits (O): Remaining bits above Element_bits that select which
//     matrix O in the array. (H_bits, Outer_bits, and L_bits may interleave
//     in general; the diagram above shows the contiguous case.)
//
// 2. Swapping H_bits and L_bits is a matrix transpose
//
// Example (float): 13 qubits, 3 SIMD bits (q0..q2), swaps (4,11), (5,12).
// Qubit q3 lies below the lowest swapped bit (q4), so it joins Element_bits:
//
//   Qubit      12 11 │ 10  9  8  7  6 │  5  4 │  3  │  2  1  0
//              H_bits│   Outer_bits   │ L_bits│  q3 │   SIMD
//              (row) │   (matrix O)   │ (col) └ Element_bits ┘
//
//   One element  = 2 SIMD groups x 8 amplitudes x 8 bytes = 128 B
//   One matrix   = 4 rows x 4 cols x 128 B                = 2 KiB
//   Entire state = 32 matrices (M0 .. M31) x 2 KiB        = 64 KiB
//
// Exchanging H_bits with L_bits leaves Outer_bits and Element_bits fixed:
//
//   Before: [H_bits][Outer_bits][L_bits][Element_bits]
//   After:  [L_bits][Outer_bits][H_bits][Element_bits]
//
// Moving every element from (H, L) to (L, H) transposes each matrix in place.
// Below is matrix O = 0 (each cell lists its two SIMD groups; rows sit 256
// groups = 16 KiB apart; brackets mark off-diagonal cells that move):
//
//   Before transpose (O = 0):
//                L = 0       L = 1       L = 2       L = 3
//            ┌───────────┬───────────┬───────────┬───────────┐
//      H = 0 │    0,1    │   [2,3]   │   [4,5]   │   [6,7]   │
//      H = 1 │ [256,257] │  258,259  │ [260,261] │ [262,263] │
//      H = 2 │ [512,513] │ [514,515] │  516,517  │ [518,519] │
//      H = 3 │ [768,769] │ [770,771] │ [772,773] │  774,775  │
//            └───────────┴───────────┴───────────┴───────────┘
//
//   After transpose (O = 0):
//                L = 0       L = 1       L = 2       L = 3
//            ┌───────────┬───────────┬───────────┬───────────┐
//      H = 0 │    0,1    │ [256,257] │ [512,513] │ [768,769] │
//      H = 1 │   [2,3]   │  258,259  │ [514,515] │ [770,771] │
//      H = 2 │   [4,5]   │ [260,261] │  516,517  │ [772,773] │
//      H = 3 │   [6,7]   │ [262,263] │ [518,519] │  774,775  │
//            └───────────┴───────────┴───────────┴───────────┘
//
// For example, m0(1, 2) = [260, 261] swaps with m0(2, 1) = [514, 515], keeping
// both SIMD groups in order (260 <-> 514, 261 <-> 515).
//
// 3. Outer swaps: exchanging a pair of matrices (m0, m1)
//
// Each outer swap exchanges two bits of O. Apply all outer swaps to
// find the partner O'. For example, suppose (6,7) is an outer swap and
// the other outer bits are zero.
//
//   q7 q6    O -> O'    Work
//    0  0    0 -> 0     Transpose matrix 0 in place (col > row)
//    0  1    1 -> 2     Swap-transpose matrices 1 and 2 (all row, col)
//    1  0    2 -> 1     Skip reverse pair (m1 < m0)
//    1  1    3 -> 3     Transpose matrix 3 in place (col > row)
//
//   m0 == m1 (O == O'):  m0(row, col) <-> m0(col, row)   col > row only
//   m0 <  m1 (O <  O'):  m0(row, col) <-> m1(col, row)   every row and col
//   m1 <  m0 (O' < O ):  skip (already visited as (m1, m0))
//
// 4. Chunks and OpenMP parallelism
//
// Consecutive outer matrices are grouped into chunks of N matrices (a power
// of two up to 256, aiming for four chunks per thread) so each chunk reuses
// one shared offset table.
//
// Because we skip m1 < m0 (O > O'), chunks near the front (small O) do more
// work than chunks near the back (large O). To keep schedule(static) balanced,
// we fold the chunk list in half and pair opposite ends:
//
//   chunk:   [ 0 ][ 1 ][ 2 ][ 3 ] | [ 4 ][ 5 ][ 6 ][ 7 ]
//             └───────────────────┼───────────────────┘  (0, 7)
//                  └──────────────┼──────────────┘       (1, 6)
//                       └─────────┼─────────┘            (2, 5)
//                            └────┴────┘                 (3, 4)
//              more work (O < O')   more skips (O > O')
//
// Each OpenMP step handles one (c0, c1) chunk pair, covering all chunks once.
// Since chunk_count is a power of two, c and (chunk_count - 1 - c) have
// inverted bits, so every skipped matrix in one mirrors an active matrix in
// the other.
//
//                         Entire state
//                              │
//          OpenMP distributes matrices O across threads
//            Each thread gets paired chunks (c0, c1)
//        Each chunk has N matrices (power of 2, <= 256)
//               Each matrix is 2^k x 2^k elements
//                              │
//           ┌──────────────────┼──────────────────┐
//           ▼                  ▼                  ▼
//        Thread 0           Thread 1           Thread 2 ...
//           │                  │                  │
//           ▼                  ▼                  ▼
//     For each chunk     For each chunk     For each chunk
//           │                  │                  │
//           ▼                  ▼                  ▼
//   For each (m0, m1)  For each (m0, m1)  For each (m0, m1)
//           │                  │                  │
//           ▼                  ▼                  ▼
//       Loop H (row)       Loop H (row)       Loop H (row)
//           │                  │                  │
//           ▼                  ▼                  ▼
//       Loop L (col)       Loop L (col)       Loop L (col)
//           │                  │                  │
//           ▼                  ▼                  ▼
//     m0(row, col)       m0(row, col)       m0(row, col)
//           ↕                  ↕                  ↕
//     m1(col, row)       m1(col, row)       m1(col, row)
//
// Matrices inside a chunk can be far apart in memory when Outer_bits are
// scattered. In the 13-qubit example, 4 threads visit 32 matrices in
// 16 chunks of N = 2 matrices each, and the 2 L_bits select 4 cols per matrix.

#ifndef QUBIT_SWAP_H_
#define QUBIT_SWAP_H_

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include "qubit_layout.h"

namespace qsim {

namespace qubit_swap_internal {

using Index = std::uint64_t;
using ScalarOffset = std::uint64_t;  // Added directly to FP* state.
using Position = unsigned;            // Qubit bit position in the state index.

inline Index Pow2(std::size_t exponent) { return Index{1} << exponent; }

constexpr Index kScalarsPerAmplitude = 2;
// Target at least 4 chunks (2 mirrored pairs) per thread for load balance.
constexpr Index kMinChunksPerThread = 4;
static_assert(kMinChunksPerThread >= 2, "Chunk pairing requires >= 2 chunks.");

// Each position must be outside SIMD and appear in at most one pair.
inline bool ValidSwapPairs(
    unsigned num_qubits, unsigned simd_bits,
    const std::vector<PositionSwap>& swaps) {
  std::vector<bool> used(num_qubits);
  for (const auto& [a, b] : swaps) {
    for (Position bit : {a, b}) {
      if (bit < simd_bits || bit >= num_qubits || used[bit]) return false;
      used[bit] = true;
    }
  }
  return true;
}

inline void NormalizeAndSortSwaps(std::vector<PositionSwap>& swaps) {
  for (auto& [lo, hi] : swaps) {
    if (lo > hi) std::swap(lo, hi);
  }
  std::sort(swaps.begin(), swaps.end(), [](PositionSwap a, PositionSwap b) {
    return a.pos_a < b.pos_a;
  });
}

// H and L qubit offsets within one matrix.
struct HLQubits {
  struct Offset {
    ScalarOffset row = 0;
    ScalarOffset col = 0;
  };

  std::vector<Offset> offsets;  // Size == 2^(H/L pair count).

  // All matrices share these row and col offsets.
  static HLQubits Build(const std::vector<PositionSwap>& pairs) {
    HLQubits hl;
    hl.offsets.assign(Pow2(pairs.size()), Offset{});
    for (Index i = 0; i < hl.offsets.size(); ++i) {
      Index bits = i;
      for (auto [l, h] : pairs) {
        if (bits & 1) {
          hl.offsets[i].row += kScalarsPerAmplitude * Pow2(h);
          hl.offsets[i].col += kScalarsPerAmplitude * Pow2(l);
        }
        bits >>= 1;
      }
    }
    return hl;
  }

  ScalarOffset ElementOffset(Index row, Index col) const {
    return offsets[row].row + offsets[col].col;
  }
};

// Outer (O) qubit positions and swaps that map matrix number O to (O, O').
struct OuterQubits {
  // Scalar offsets of matrices O and O'. They may be identical.
  struct OffsetPair {
    ScalarOffset offset;
    ScalarOffset partner_offset;
  };

  std::vector<Position> positions;
  std::vector<PositionSwap> swaps;

  // O counts matrices in order (0, 1, 2, ...), but its bits need not be
  // contiguous in the amplitude index. Scatter them around the H and L bits.
  //
  //   Swaps (3,7), (5,9). O = 5 (binary 101), positions = {4, 6, 8}.
  //
  //   Position    q9  q8  q7  q6  q5  q4  q3 │ q2  q1  q0
  //   Field        H   O   H   O   L   O   L │    SIMD
  //   Amplitude    0   1   0   0   0   1   0 │  0   0   0  = 272
  //   Offsets(5) converts amplitude index 272 to scalar offset 544.
  static Index ScatterBits(
      Index index, const std::vector<Position>& bit_positions) {
    Index offset = 0;
    for (Position bit : bit_positions) {
      if (index & 1) offset |= Pow2(bit);
      index >>= 1;
    }
    return offset;
  }

  static OuterQubits Build(
      Position element_bits, unsigned num_qubits,
      const std::vector<PositionSwap>& hl_pairs,
      std::vector<PositionSwap> outer_swaps) {
    Index hl_mask = 0;
    for (auto [lo, hi] : hl_pairs) hl_mask |= Pow2(lo) | Pow2(hi);

    OuterQubits outer;
    outer.swaps = std::move(outer_swaps);
    for (Position bit = element_bits; bit < num_qubits; ++bit) {
      if ((hl_mask & Pow2(bit)) == 0) outer.positions.push_back(bit);
    }
    return outer;
  }

  // Place O in the amplitude index, leaving H and L zero. Apply the
  // remaining swaps to get O' before converting both indices to scalar offsets.
  OffsetPair Offsets(Index o) const {
    const Index amplitude_index = ScatterBits(o, positions);
    Index partner_index = amplitude_index;
    for (auto [lo, hi] : swaps) {
      const bool lo_value = (partner_index & Pow2(lo)) != 0;
      const bool hi_value = (partner_index & Pow2(hi)) != 0;
      // Exchanging unequal bits is equivalent to flipping both.
      if (lo_value != hi_value) partner_index ^= Pow2(lo) | Pow2(hi);
    }
    return {
        kScalarsPerAmplitude * amplitude_index,
        kScalarsPerAmplitude * partner_index};
  }
};

// Split normalized swaps, sorted by lower position, into matrix coordinates
// (H/L) and swaps between matrices (O).
template <typename FP>
struct SwapPartition {
  std::vector<PositionSwap> hl_pairs;
  std::vector<PositionSwap> outer_swaps;

  // A 16 KiB region holds 2^11 single-precision complex amplitudes
  // or 2^10 double-precision amplitudes.
  static constexpr Position kLocalBits = sizeof(FP) == 4 ? 11 : 10;

  static bool IsCrossing(PositionSwap pair) {
    return pair.pos_a < kLocalBits && pair.pos_b >= kLocalBits;
  }

  static bool IsLocal(PositionSwap pair) {
    return pair.pos_b < kLocalBits;
  }

  static unsigned MaxHLPairs(
      unsigned num_qubits, Position element_bits, unsigned num_threads) {
    // Each H/L pair doubles the number of row streams and
    // quadruples the matrix footprint. Limit the transpose to
    // 16 rows for elements up to 64 B and 8 rows for larger
    // elements to reduce cache and TLB pressure. Additional
    // pairs are handled by the outer matrix permutation.
    const Index element_bytes =
        Pow2(element_bits) * kScalarsPerAmplitude * sizeof(FP);
    const unsigned max_pairs = element_bytes <= 64 ? 4 : 3;
    const Index min_matrices = kMinChunksPerThread * num_threads;

    // Each H/L pair doubles the row and column counts of each matrix,
    // leaving one quarter as many matrices to distribute across threads.
    Index matrices = Pow2(num_qubits - element_bits);
    unsigned pairs = 0;
    while (pairs < max_pairs && matrices / 4 >= min_matrices) {
      matrices /= 4;
      ++pairs;
    }
    return pairs;
  }

  static SwapPartition Build(
      unsigned num_qubits, Position element_bits, unsigned num_threads,
      const std::vector<PositionSwap>& swaps) {
    const unsigned max_pairs =
        MaxHLPairs(num_qubits, element_bits, num_threads);

    // Reserve slots for crossing pairs, then fill unused slots with local
    // pairs. Taking the lowest positions in each class in input order
    // keeps column offsets in increasing order.
    const unsigned crossing_count =
        std::count_if(swaps.begin(), swaps.end(), IsCrossing);
    unsigned crossing_slots = std::min(max_pairs, crossing_count);
    unsigned local_slots = max_pairs - crossing_slots;

    // Alternative: take the first max_pairs swaps, stopping at the first
    // pos_a >= kLocalBits. This sorted prefix favors nearby columns, but
    // local pairs can crowd out crossing pairs and reduce distant row reuse.
    SwapPartition partition;
    for (auto pair : swaps) {
      if (IsCrossing(pair) && crossing_slots > 0) {
        partition.hl_pairs.push_back(pair);
        --crossing_slots;
      } else if (IsLocal(pair) && local_slots > 0) {
        partition.hl_pairs.push_back(pair);
        --local_slots;
      } else {
        partition.outer_swaps.push_back(pair);
      }
    }
    return partition;
  }
};

// H, O and L bits may be interleaved. Preserve the correspondence
// between H and L bits even when swap pairs cross.
struct MatrixLayout {
  using OffsetPair = OuterQubits::OffsetPair;

  Index scalars_per_element = 0;
  HLQubits hl;
  OuterQubits outer;

  template <typename FP>
  static MatrixLayout Build(
      unsigned num_qubits, std::vector<PositionSwap> swaps,
      unsigned num_threads) {
    NormalizeAndSortSwaps(swaps);

    // Every bit below the first swap stays inside the element.
    const Position element_bits = swaps.front().pos_a;
    auto [hl_pairs, outer_swaps] = SwapPartition<FP>::Build(
        num_qubits, element_bits, num_threads, swaps);
    return MatrixLayout{
        kScalarsPerAmplitude * Pow2(element_bits),
        HLQubits::Build(hl_pairs),
        OuterQubits::Build(
            element_bits, num_qubits, hl_pairs, std::move(outer_swaps)),
    };
  }

  // Each H/L pair doubles both the number of rows and cols.
  Index Dim() const { return hl.offsets.size(); }
  Index MatrixCount() const { return Pow2(outer.positions.size()); }
  OffsetPair MatrixOffsetPair(Index matrix_index) const {
    return outer.Offsets(matrix_index);
  }
  ScalarOffset ElementOffset(Index row, Index col) const {
    return hl.ElementOffset(row, col);
  }
};

// A view of one matrix O. Its data and layout belong to the caller.
template <typename FP>
struct Matrix {
  FP* data;
  const MatrixLayout& layout;

  Index Dim() const { return layout.Dim(); }
  Index ScalarsPerElement() const { return layout.scalars_per_element; }

  // Compare matrix views by position in state.
  bool operator==(const Matrix& other) const { return data == other.data; }
  bool operator<(const Matrix& other) const { return data < other.data; }

  // Return the first scalar of the element at (row, col).
  FP* operator()(Index row, Index col) const {
    return data + layout.ElementOffset(row, col);
  }
};

template <typename FP>
struct MatrixChunk;

// Groups consecutive outer matrices into power-of-two chunks so first_o and
// local index i have disjoint bits. Scattering and swapping keep offsets
// disjoint (no carries), so each chunk reuses shared offsets via first + local.
//
// Chunks are exposed as mirrored pairs (c, chunk_count - 1 - c) rather than
// individually: skipping reverse matrix pairs (m1 < m0) leaves front chunks
// busier than back chunks, so pairing opposite ends balances schedule(static)
// across threads without dynamic scheduling contention.
template <typename FP>
struct MatrixChunks {
  FP* state;
  const MatrixLayout& layout;
  // Signed for OpenMP loop compatibility on MSVC.
  std::int64_t chunk_count = 0;
  std::vector<MatrixLayout::OffsetPair> offsets;  // Offsets within one chunk.

  // One OpenMP chunk visits this many consecutive O values. A thread can
  // run several chunks. Keep at least kMinChunksPerThread per thread when
  // possible. A power of two lets us reuse the same offsets in every chunk.
  static Index MatricesPerChunk(Index matrix_count, unsigned num_threads) {
    assert(num_threads > 0);
    constexpr Index kMaxMatricesPerChunk = 256;
    const Index min_chunks = kMinChunksPerThread * num_threads;
    Index matrices = 1;
    while (matrices < kMaxMatricesPerChunk &&
           matrix_count / (2 * matrices) >= min_chunks) {
      matrices *= 2;
    }
    return matrices;
  }

  static MatrixChunks Build(
      FP* state, const MatrixLayout& layout, unsigned num_threads) {
    const Index matrix_count = layout.MatrixCount();
    const Index matrices_per_chunk =
        MatricesPerChunk(matrix_count, num_threads);
    const std::int64_t chunk_count = matrix_count / matrices_per_chunk;
    assert(chunk_count >= 2 && chunk_count % 2 == 0);
    std::vector<MatrixLayout::OffsetPair> offsets;
    offsets.reserve(matrices_per_chunk);
    for (Index i = 0; i < matrices_per_chunk; ++i) {
      offsets.push_back(layout.MatrixOffsetPair(i));
    }
    return MatrixChunks{state, layout, chunk_count, std::move(offsets)};
  }

  std::int64_t ChunkPairCount() const { return chunk_count / 2; }
  std::pair<MatrixChunk<FP>, MatrixChunk<FP>> ChunkPair(
      std::int64_t pair_index) const;
};

// A view of one chunk inside MatrixChunks.
template <typename FP>
struct MatrixChunk {
  FP* first_data;
  FP* first_partner_data;
  const MatrixChunks<FP>& chunks;

  static MatrixChunk At(
      const MatrixChunks<FP>& chunks, std::int64_t chunk_index) {
    const Index first_o = chunk_index * chunks.offsets.size();
    const auto first = chunks.layout.MatrixOffsetPair(first_o);
    return {
        chunks.state + first.offset, chunks.state + first.partner_offset,
        chunks};
  }

  Index MatrixCount() const { return chunks.offsets.size(); }

  std::pair<Matrix<FP>, Matrix<FP>> MatrixPair(Index i) const {
    const auto [offset, partner_offset] = chunks.offsets[i];
    const Matrix<FP> m0{first_data + offset, chunks.layout};
    const Matrix<FP> m1{first_partner_data + partner_offset, chunks.layout};
    return {m0, m1};
  }
};

template <typename FP>
inline std::pair<MatrixChunk<FP>, MatrixChunk<FP>> MatrixChunks<FP>::ChunkPair(
    std::int64_t pair_index) const {
  const auto c0 = MatrixChunk<FP>::At(*this, pair_index);
  const auto c1 = MatrixChunk<FP>::At(*this, chunk_count - 1 - pair_index);
  return {c0, c1};
}

// Each call exchanges distinct, non-overlapping elements. This guarantee
// applies to the elements even when both belong to the same matrix.
template <typename FP>
inline void SwapElements(
    FP* __restrict__ a, FP* __restrict__ b, Index scalars_per_element) {
  for (Index i = 0; i < scalars_per_element; ++i) {
    const FP temp = a[i];
    a[i] = b[i];
    b[i] = temp;
  }
}

// Transpose the matrix pair in place: m0(row, col) <-> m1(col, row).
template <typename FP>
inline void TransposeMatrixPair(Matrix<FP> m0, Matrix<FP> m1) {
  const Index dim = m0.Dim();
  const Index scalars_per_element = m0.ScalarsPerElement();
  const bool self_transpose = m0 == m1;

  for (Index row = 0; row < dim; ++row) {
    const Index first_col = self_transpose ? row + 1 : 0;
    for (Index col = first_col; col < dim; ++col) {
      SwapElements(m0(row, col), m1(col, row), scalars_per_element);
    }
  }
}

// Transpose every unique matrix pair (m0 <= m1) in one chunk.
template <typename FP>
inline void TransposeChunk(const MatrixChunk<FP>& chunk) {
  for (Index i = 0; i < chunk.MatrixCount(); ++i) {
    const auto [m0, m1] = chunk.MatrixPair(i);
    if (m1 < m0) continue;

    TransposeMatrixPair(m0, m1);
  }
}

}  // namespace qubit_swap_internal

// Swap disjoint pairs of bit positions outside SIMD in place.
template <typename FP>
inline void ApplyBitPairSwaps(
    FP* state, unsigned num_qubits, [[maybe_unused]] unsigned simd_bits,
    const std::vector<PositionSwap>& swaps, unsigned num_threads) {
  using namespace qubit_swap_internal;
  static_assert(std::is_same_v<FP, float> || std::is_same_v<FP, double>,
                "Qubit swaps require float or double state data.");
  if (swaps.empty()) return;
  assert(ValidSwapPairs(num_qubits, simd_bits, swaps));

  const auto layout = MatrixLayout::Build<FP>(num_qubits, swaps, num_threads);
  const auto matrix_chunks =
      MatrixChunks<FP>::Build(state, layout, num_threads);

  const auto pair_count = matrix_chunks.ChunkPairCount();
#pragma omp parallel for schedule(static) num_threads(num_threads)
  for (std::int64_t pair_index = 0; pair_index < pair_count; ++pair_index) {
    const auto [c0, c1] = matrix_chunks.ChunkPair(pair_index);
    TransposeChunk(c0);
    TransposeChunk(c1);
  }
}

}  // namespace qsim

#endif  // QUBIT_SWAP_H_
